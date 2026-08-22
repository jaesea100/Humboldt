# Puzzle — Operations

How to run everything. Current as of 2026-06-08 (uses the renamed files). Front door: `README.md`; how it works: `ARCHITECTURE.md`.

> **zsh note:** zsh does not treat `#` as a comment on an interactive line — paste commands **without** inline `#` comments.
> All commands run from the `puzzle/` directory with your venv active. `.env` holds `SUPABASE_*`, `DEEPSEEK_*` keys.

---

## 1. Start the server

```bash
uvicorn server:app --port 8000
```
Runs with the shipped defaults (`PUZZLE_QNORM=family`, blend 0.7, fusion baseline, rerank off). To override any flag, prefix it: `PUZZLE_QNORM=off uvicorn server:app --port 8000`.

Verify the live config before trusting any run (the recurring gotcha — a stale server on port 8000 once invalidated an A/B):
```bash
curl -s -X POST http://localhost:8000/query -H 'content-type: application/json' -d '{"query":"ping","top_k":1}' | python3 -c "import sys,json;print(json.load(sys.stdin)['scoring'])"
```

## 2. Run the stress test

```bash
lsof -ti:8000 | xargs kill -9 2>/dev/null; sleep 1
uvicorn server:app --port 8000 > srv.log 2>&1 &
until curl -s -X POST http://localhost:8000/query -H 'content-type: application/json' -d '{"query":"ping","top_k":1}' >/dev/null 2>&1; do sleep 1; done
python eval/stress_test.py --server http://localhost:8000 --categories ABCDEFGH --output stress_run
lsof -ti:8000 | xargs kill -9 2>/dev/null
```
`eval/stress_test.py` imports `eval/stress_test_base.py` (test cases + scoring). Output: `stress_run_<hash>.json/.csv`. Headline metric = mechanism_accuracy (fraction of top-5 whose family matches target). Current baseline: **26/28, mech 0.921**.

**One-command gate (stress + degeneracy guard):**
```bash
bash run_checks.sh
```
Boots the server with shipped defaults, runs the 28-test suite **and** `test_score_degeneracy.py` (asserts no identical/tied fused scores), then prints a combined PASS/FAIL verdict (guard must pass; stress core ≥ `MIN_CORE`, default 24). Use before shipping any retrieval/scoring change. Pass extra env through, e.g. `bash run_checks.sh PUZZLE_TIEBREAK=off`.

## 3. A/B harnesses (one command each, auto-compare)

| Script | What it sweeps |
|---|---|
| `bash run_qnorm_ab.sh` | qnorm off vs family vs family-repeat; flags every fix/regression + reproducibility |
| `bash run_qnorm_blend_sweep.sh` | `PUZZLE_QNORM_BLEND` ∈ {1.0, 0.7, 0.5}: stress score + demo breadth |
| `bash run_stage1_ab.sh` | reranker arms (the closed experiment) |

**Diagnostics** (server probes, no stress run): `diag_recall.sh`, `diag_isolate.sh`, `diag_confirm.sh`, `diag_qnorm.sh`, `diag_demo.sh`.

Methodology each harness honors: **free port 8000 → verify the live `scoring` block → run → reproduce ≥2× before believing a delta.**

## 4. Add a new domain (full ingestion)

```bash
python lookup_concepts.py                  # find clean OpenAlex concept IDs; paste output, pick mechanism/phenomenon concepts (not clinical/stats)
# (edit ingest.py: add the domain to DOMAINS with verified concept_ids + relevance prompt)
python ingest.py --domains <name>          # skips COMPLETED_DOMAINS; only fetches the new one
bash run_pipeline.sh                        # pass1 → pass2 → pass3 (new papers only)
python3 embed_p2.py                         # P2 vectors (canonical + causal)
python3 embed_p3.py --null-only            # P3 vectors (paginated)
```
Then re-run the stress test (§2). Watch `abstraction` stays 1.000 — a domain that introduces a banned word (e.g. "trophic") leaks into the neutral text.

### Rephrase specific papers (P3 fix without re-ingesting)
```bash
python pass3_rephrase.py --rephrase-ids W123 W456 ...
python3 embed_p3.py --null-only            # re-embed the changed P3 vectors
```

## 5. Common gotchas

- **Stale server on :8000** → always `lsof -ti:8000 | xargs kill -9` first, then verify `scoring`.
- **`.env` has a stray line** (`sour`) → the scripts already source only valid `KEY=VALUE` lines; if running manually, that line errors harmlessly. Consider deleting it.
- **qnorm adds a DeepSeek call per query** → stress/A-B runs are a bit slower; fine. To benchmark raw speed, `PUZZLE_QNORM=off`.
- **Reproduce before believing** → query-rewrite + LLM-classify carry mild nondeterminism; require 2 identical runs for any decision.
- **Don't trust a metric gain alone** → mechanism_accuracy is a proxy; confirm cross-domain usefulness on the demo bridge questions (`diag_demo.sh`).

## 6. Quick flag reference

`PUZZLE_QNORM` (off|family|phrase, default family) · `PUZZLE_QNORM_BLEND` (0–1, default 0.7) · `PUZZLE_FUSION` (baseline|balanced|causal_max) · `PUZZLE_W_P2/_P3/_CAUSAL` · `PUZZLE_RERANK` (off|cross_encoder) · `PUZZLE_RERANK_ALPHA` · `PUZZLE_TIEBREAK` (on|off, default on) · `PUZZLE_FILL_LEGS` (off, rejected experiment). Full table in `ARCHITECTURE.md` §5.
