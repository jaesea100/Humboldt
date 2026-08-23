# Runbook: Full Ingest → Embed Pipeline

How to rebuild the Puzzle corpus end to end — from OpenAlex ingest through the three
extraction passes to the retrieval vectors — plus every fix/gotcha discovered during the
2026-07-04/05 full rebuild. Follow top to bottom for a clean rebuild; jump to
[§7 Gotchas](#7-gotchas--fixes-read-before-you-run) if something hangs or misbehaves.

**Pipeline shape:**
`papers` (ingest) → `pass_1` (extract) → `pass_2` (classify) → `pass_3` (neutralize) →
`embeddings` (P2 + P3 + causal vectors) → search is live.

Downstream tables (`pass_1/2/3`, `embeddings`) all have `ON DELETE CASCADE` FKs to
`papers.paper_id`, so wiping `papers` cascades to everything.

---

## 0. Environment (do this first — see §7.1 for why)

- **`venv/` is a symlink to `~/puzzle-venv`** (a real venv on local disk, off the
  iCloud-synced `~/Desktop`). This is mandatory: torch on iCloud gets cloud-evicted and
  `import torch` hangs forever. If `venv` is ever a real dir on Desktop again, rebuild:
  ```bash
  uv venv ~/puzzle-venv && VIRTUAL_ENV=$HOME/puzzle-venv uv pip install -r requirements.txt
  rm -rf venv && ln -s ~/puzzle-venv venv
  ```
- **Always export offline flags** for any torch/model step to avoid a HuggingFace hub
  network check on load:
  ```bash
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ```
- `.env` holds `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `DEEPSEEK_API_KEY`, `OPENALEX_API_KEY`.
- Sanity check before starting:
  ```bash
  venv/bin/python -c "import torch; print('torch', torch.__version__)"   # must return in <15s
  ```

---

## 1. Back up before any destructive step

The rebuild wipes `papers` (cascading to all derived tables). Snapshot first.

**In-DB snapshots** (fast, same project; backup tables have no FK so they survive the cascade):
```sql
create table papers_backup_YYYY_MM_DD     as select * from papers;
create table pass_1_backup_YYYY_MM_DD     as select * from pass_1;
create table pass_2_backup_YYYY_MM_DD     as select * from pass_2;
create table pass_3_backup_YYYY_MM_DD     as select * from pass_3;
create table embeddings_backup_YYYY_MM_DD as select * from embeddings;   -- ~400 MB, slowest
```
Run each `CREATE TABLE AS` **individually** — a batched multi-statement call can time out
on the big `embeddings` copy and roll back (see §7.6).

**Offsite export** of the irreplaceable source metadata:
```bash
venv/bin/python - <<'EOF'
import os, json
from dotenv import load_dotenv; from supabase import create_client
load_dotenv(); sb = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
rows, off = [], 0
while True:
    r = sb.table("papers").select("*").range(off, off+999).execute()
    rows += r.data
    if len(r.data) < 1000: break
    off += 1000
json.dump(rows, open("data/backups/papers_backup_YYYY_MM_DD.json","w"))
print("exported", len(rows))
EOF
```
Verify backup row counts == originals before proceeding.

---

## 2. Wipe (only after backup verified)

```sql
TRUNCATE TABLE papers CASCADE;   -- clears papers + pass_1/2/3 + embeddings
```
Confirm all five are 0 and the `*_backup_*` tables are intact.

---

## 3. Ingest (`ingest.py`)

Fetches OpenAlex works per domain, applies cheap filters + an LLM relevance filter, writes
accepted papers to `papers`. Domains are configured in `ingest.py`'s `DOMAINS` dict, keyed by
OpenAlex `primary_topic.subfield.id` / `primary_topic.id` (not the legacy `concepts.id`).

```bash
venv/bin/python ingest.py --list                 # show domains
venv/bin/python -u ingest.py > data/runs/ingest.log 2>&1   # all domains
# or a subset:
venv/bin/python -u ingest.py --domains economics,finance > data/runs/ingest_econfin.log 2>&1
```

- Relevance filter model: **`deepseek-v4-flash` with thinking disabled** (see §7.2).
- Concurrency: `INGEST_RELEVANCE_WORKERS` (default 4).
- Safety cap: `max_candidates` per domain (default 6000) stops a low-yield domain instead
  of grinding forever — a domain can legitimately finish short of its `target_count` if the
  topic is sparse in mechanism papers (see §7.7).
- Cost is captured per domain + run total (cache-aware) and written to
  `data/runs/full_reingest_summary_*.json`.

**Verify:** `select domain, count(*) from papers group by domain;`

---

## 4. pass_1 — extraction (`pass1.py`)

Extracts a structured finding per paper (`{finding, source_span, role, confidence}`), gated
by the v6 **sentence-role eligibility** check: papers whose result isn't a genuine FINDING
(or is LOW confidence) are rejected and get **no pass_1 row** (~15% drop is normal — they're
excluded from search by design). Stores `results` as the finding string; role/confidence ride
along in `grounding_flags`.

```bash
HF_HUB_OFFLINE=1 PASS1_WORKERS=6 PASS_MAX_USD=5 \
  venv/bin/python -u pass1.py > data/runs/pass1.log 2>&1
# sample first (measure cost/paper before the full run):
venv/bin/python -u pass1.py --limit 40
```

- `PASS1_WORKERS` — concurrent workers (default 6).
- `PASS_MAX_USD` — budget ceiling; stops cleanly + resumable if spend crosses it (§7.4).
- `--limit N` — process only N papers (cost sampling).
- Resumable: re-running skips papers already in `pass_1`.

**Verify:** `select count(*) from pass_1;`

---

## 5. pass_2 & pass_3 — classify + neutralize (`pass2.py`, `pass3.py`)

pass_2 maps each finding onto the fixed mechanism ontology and builds `canonical_sentence`
+ `causal_summary`. pass_3 refines to a domain-neutral `canonical_sentence_p3` (the core
cross-domain space). Both are concurrent + budget-capped, same flags as pass_1.

```bash
HF_HUB_OFFLINE=1 PASS2_WORKERS=6 PASS_MAX_USD=3.5 \
  venv/bin/python -u pass2.py > data/runs/pass2.log 2>&1
HF_HUB_OFFLINE=1 PASS3_WORKERS=6 PASS_MAX_USD=2.0 \
  venv/bin/python -u pass3.py > data/runs/pass3.log 2>&1
```

Set the two `PASS_MAX_USD` caps so their **sum** is under your remaining DeepSeek balance
(each pass checks its own meter, which resets per run). Both take `--limit N` for sampling;
both resume by skipping already-processed rows.

**Verify:** `select count(*) from pass_2;` and `select count(*) from pass_3;`

---

## 6. Embeddings — P2 + P3 vectors (`embed_p2.py`)

Local bge-large (`BAAI/bge-large-en-v1.5`) — **no API cost**, no DeepSeek. Generates the
retrieval vectors. Run P2 first (creates the `embeddings` rows), then P3 (updates `vector_p3`).

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv/bin/python -u embed_p2.py        > data/runs/embed_p2.log 2>&1
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 venv/bin/python -u embed_p2.py --p3   > data/runs/embed_p3.log 2>&1
```

- **P2** writes `vector_canonical`. (Until 2026-08-23 it also wrote
  `vector_mechanism_types`, `vector_causal_summary` and `vector_constraints`;
  migration 016 dropped all three — none was ever read by retrieval.)
- **P3** writes `vector_p3` (weighted highest in retrieval).
- Serial + local-CPU; P2 on ~8k papers is ~50 min, P3 is faster.
- The old **1000-row cap bug is fixed** (§7.5) — a single `--p3` run now covers the whole
  corpus. If you're on an older checkout, loop `--p3` until it reports "Found 0".
- SPECTER2 is **abandoned**. The three `vector_*_specter2` columns were dropped in
  migration 016 with zero rows ever populated, and `PUZZLE_EMBED_MODEL` no longer
  exists. Everything is `BAAI/bge-large-en-v1.5` at 1024 dimensions.

**Verify coverage:**
```sql
select
  (select count(*) from embeddings where vector_canonical is not null) as has_p2,
  (select count(*) from embeddings where vector_p3 is not null)        as has_p3,
  (select count(*) from pass_3) as pass_3;
```
`has_p3` should ≈ `pass_3` (a few papers with empty `canonical_sentence_p3` are correctly skipped).

---

## 6b. Confirm search is live

```bash
PUZZLE_REQUIRE_AUTH=off PUZZLE_PRELOAD_EMBED=on HF_HUB_OFFLINE=1 \
  venv/bin/python -m uvicorn server:app --port 8000 &
curl -s -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"query":"how do cascading failures propagate through a network until the system collapses","top_k":5}'
```
Expect cross-domain hits (e.g. social contagion + pulse-coupled oscillators + financial
network contagion) — that's the P2+P3+causal fusion working on the new corpus.

---

## 7. Gotchas & fixes (read before you run)

### 7.1 iCloud eviction hangs `import torch` (the big one)
**Symptom:** any torch step (`embed_p2.py`, the server) hangs with an empty log and ~0% CPU,
sometimes for 50+ minutes. A `faulthandler` traceback shows it stuck in `torch/__init__.py`
`dlopen`/`get_data`.
**Cause:** the project is on `~/Desktop` (iCloud-synced) and the disk is near-full, so macOS
"Optimize Storage" **cloud-evicts torch's files** (`ls -lO` shows the `dataless` flag). On
import, torch blocks waiting for iCloud to stream the file back, which stalls indefinitely.
**Fix:** keep the venv on local disk — `venv` → `~/puzzle-venv` (see §0). Code can stay on
Desktop (small files materialize instantly); only the multi-GB venv must be off iCloud.
**Diagnose:** `find venv/ -flags dataless | wc -l` (nonzero = evicted). Long-term, free disk
or disable iCloud "Optimize Mac Storage".

### 7.2 `deepseek-v4-flash` defaults to thinking mode → empty completions
**Symptom:** every relevance/extraction call returns empty content; everything gets rejected;
runs also hang (all workers block on slow thinking-mode calls).
**Cause:** `deepseek-chat` is deprecated (2026-07-24) and maps to `deepseek-v4-flash`, which
**defaults to thinking mode** — it burns the token budget on hidden reasoning and returns
`""`.
**Fix:** pass `extra_body={"thinking": {"type": "disabled"}}` on the call (already done in
`ingest.py`). pass_1/2/3 still use the `deepseek-chat` alias, which is non-thinking, so they're
unaffected until the alias sunsets — migrate them the same way before 2026-07-24.

### 7.3 DeepSeek prompt caching makes cost ~10× lower than naive estimates
Relevance/extraction prompts put the fixed instruction block first and the abstract last, so
DeepSeek caches the prefix (~80–86% cache-hit observed). Cache-hit input is $0.0028/M vs
$0.14/M cache-miss. **Always estimate cost from measured `response.usage`
(cache_hit/miss/completion tokens), not `calls × miss-price`** — the naive estimate was ~13×
too high. All stages now capture real usage via `deepseek_cost.CostMeter`.

### 7.4 No cost ceiling → add `PASS_MAX_USD` (analog of ingest's `max_candidates`)
The passes had no spend guard; on a limited balance a run could hit insufficient-balance
mid-pass and leave a broken partial state. `PASS_MAX_USD` stops a pass cleanly when measured
spend crosses it (cancels pending work / breaks the loop) and is resumable. Set per-pass caps
so their sum stays under the remaining DeepSeek balance.

### 7.5 P3 embedding silently capped at 1000 rows — FIXED
**Symptom:** `embed_p2.py --p3` reported "Found 1000 papers to embed (P3)" even with ~8k
pass_3 rows, leaving most papers with NULL `vector_p3` (the highest-weighted leg).
**Cause:** `get_unembedded_p3()` used the RPC `get_null_vector_p3_ids`, and PostgREST caps
results at 1000 rows.
**Fix (2026-07-05):** `get_unembedded_p3()` now paginates a `.is_("vector_p3","null")` filter
(the client supports IS-NULL on vector columns fine — the old "can't filter NULL" comment was
wrong). One `--p3` run covers the whole corpus. Watch for the same 1000-cap pattern in any
other `.rpc(...)` or unranged `.select()` that can return >1000 rows.

### 7.6 Client/network stalls → set explicit timeouts
Without a timeout, one slow DeepSeek call (or a concurrent-load stall) blocks a worker
forever, which looks like a hang. All DeepSeek clients now set `timeout=30–60, max_retries=1–2`
so a slow call fails fast into the retry/error path. Same lesson for big in-DB `CREATE TABLE
AS`: run them one at a time so the MCP/HTTP layer doesn't time out and roll back.

### 7.7 Low-yield domains stop short of target — usually correct, not a bug
Some OpenAlex subfields (e.g. broad `Economics and Econometrics`) contain mostly non-mechanism
papers, so the relevance filter correctly rejects 80–93% and the domain hits `max_candidates`
before `target_count`. Before raising the cap, check the rejected titles — if they're genuinely
off-mechanism, the shortfall is real scarcity. If a whole domain over-rejects, the topic IDs may
be mis-scoped (that's why `economics_finance` was split into `economics` (subfield 2002) +
`finance` (subfield 2003) with broad mechanism prompts).

### 7.8 CR-only line endings in `embed_p2.py`
`embed_p2.py` uses classic-Mac `\r` line terminators, so `grep`/line-based edit tools see it as
one line. Edit it with a byte-aware script that preserves `\r`, or convert to `\n` deliberately.

---

## 8. Reference: last full run (2026-07-04/05)

| stage | result | measured DeepSeek cost |
|---|---|---|
| ingest (11 domains, incl. econ/finance split) | 9,498 papers | $1.68 + $0.09 |
| pass_1 | 8,028 rows (15.5% gated out) | $1.06 |
| pass_2 | 8,028 rows | $1.82 |
| pass_3 | 8,021 rows | $0.43 |
| embeddings (P2/P3/causal) | ~8,020–8,027 each | $0 (local) |
| **total** | | **~$5.06** |

Cache-hit ratios ran ~70–86% across stages. Concurrency ≈ 6 workers per pass; ~100–150
papers/min steady-state.
