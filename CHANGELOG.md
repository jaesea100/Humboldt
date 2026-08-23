# Changelog

## [1.3.0] — 2026-08-23 — Ship the measured retrieval weights

### Changed
- **Default fusion preset is now `abstract` (abstract 1.0), replacing
  `baseline` (P2 0.45 / P3 0.55).** This ships a conclusion that was measured in
  July and never applied. Against 26,692 cross-domain co-citation positives —
  200 queries, 9,678-paper pool, no LLM judge anywhere — the raw abstract alone
  scores recall@100 **0.1615** against the shipped config's **0.1194**: +35%
  relative, p = 0.017 paired Wilcoxon. The P3 leg alone scores 0.1038,
  *significantly worse* than the baseline it dominated (p = 0.003). 200 random
  draws across the weight simplex beat single-leg abstract by only 1.3%, and the
  winning draw put 75% of its weight on abstract anyway.

  `abstract_only` is the non-overfit result: it is a fixed config, whereas the
  random-search winner was tuned and scored on the same 200 queries.

  **What this does not mean.** P2 and P3 carry zero *ranking* weight but are
  still fetched and still returned as `score_p2`/`score_p3`, and `pass_3` still
  drives the mechanism family, the routing chip and the analogy text in the UI.
  The domain-neutral space stopped ranking; it did not stop explaining.

  **Caveat on the figure.** The benchmark scored full-corpus with no top-k
  truncation, while the server fuses truncated top-k lists. The *ordering* is
  what was significance-tested; 0.1615 is an upper bound on the live path.

- `PUZZLE_FUSION=baseline` still resolves to P2 0.45 / P3 0.55. It was kept
  deliberately rather than redefined: six A/B harnesses under `experiments/` pass
  `PUZZLE_FUSION=baseline` to hold fusion constant while isolating another
  variable, and silently changing what that name means would have invalidated
  every one of them.

### PREREQUISITE — DONE 2026-08-23
`vector_abstract` was populated for only **9,684 of 11,470** rows, which would
have left **1,786 papers ranking on a floor score** under the new default. The
backfill has been run: coverage is now **11,470 of 11,470**, verified against the
database, and all three retrieval RPCs return rows.

The backfill itself hit `statement timeout` at first. `VACUUM FULL` rewrites at
fillfactor 100, so pages had no free space and HOT updates were impossible —
measured `n_tup_upd=29, n_tup_hot_upd=0`. Every row update was inserting into
both HNSW indexes over columns the update never touched. Dropping the two
indexes for the duration fixed it (HOT rose to 72%) and they were rebuilt after.
Written up in migration 016. It is local CPU embedding — no LLM, no API
spend — and it is resumable, pages past the PostgREST 1000-row cap, and
re-checks its own coverage on exit.

### Deliberately not done
Four changes were considered and rejected as speculative rather than measured:
re-validating query normalisation (its evidence is circular, but nothing has
measured it on the honest benchmark); recomputing the stale `vector_p3` vectors
(a confirmed defect, but it repairs the leg that measured *worst*); adding an
HNSW index on `vector_abstract` (the sequential scan over 9,684 rows is fast and
returns *exact* neighbours — an index would cost ~80 MB and make results
approximate); and the reranker, multi-vector and domain-cap changes, all three
already measured net-negative.

## [1.2.0] — 2026-08-23 — Database cleanup, and the repo caught up to it

The database was over its storage limit at 1,192 MB. It is now **465 MB**, with
**every paper kept** — 13,529 papers, 11,470 embeddings, unchanged. The saving
came from dropping things nothing read, not from deleting corpus.

### Database
- **Dropped the 2026-07-04 backup snapshot** (migration 015). Five tables and three
  `*_backup()` RPCs. Superseded — 7,061 rows against a live 13,529 — and all five
  had **Row Level Security disabled with no policies** while every live table has
  it on, leaving 34,769 rows readable *and writable* by the `anon` role. The
  publishable key that reaches it was in a public repository at the time.
- **Dropped six of nine vector columns** (migration 016). `vector_mechanism_types`
  and `vector_constraints` were fully populated and never read.
  `vector_causal_summary` was fully populated but carried weight 0 by default, and
  the one configuration that leaned on it measured recall@100 0.1134 against a
  0.1194 baseline — worse than the thing it was meant to improve, on the project's
  own benchmark. The three `*_specter2` columns had **zero rows**; that migration
  was specified in 006/007 and never run.
- Reclaiming the space needed a table rewrite, since `DROP COLUMN` is metadata-only
  and the vectors live in TOAST. `VACUUM FULL` kept dying silently at Supabase's
  2-minute `statement_timeout` because it also rebuilds the HNSW indexes. Dropping
  those first, vacuuming, then recreating them worked. Written up in 016.

### Repo, brought in line
- `server.py` — removed `PUZZLE_CORPUS`/`BACKUP_MODE`, the `PUZZLE_EMBED_MODEL`
  SPECTER2 path, the `_tbl()`/`_rpc()` indirection they needed, and the whole
  causal leg (`search_causal`, `CAUSAL_WEIGHT`, `PUZZLE_W_CAUSAL`, the `balanced`
  and `causal_max` presets, and the causal fields in the scoring response).
  **The tiebreaker was the dangerous one:** `PUZZLE_TIEBREAK` defaults to `on` and
  read `vector_causal_summary`, so it would have thrown at runtime on any tied
  score. It now uses `vector_abstract` — the strongest space on the co-citation
  benchmark, and weight 0 under the default preset, so it stays independent of the
  score it is breaking ties in.
- `embed_p2.py` — was inserting three dropped columns, which would have failed for
  every newly embedded paper. Now writes `vector_canonical` only. Also converted
  from classic-Mac CR-only line endings to LF; GitHub had been rendering the entire
  file as a single line.
- `eval/cocitation_weight_sweep.py` — the current benchmark of record read the
  dropped column. Causal leg removed so it still runs.
- `eval/weight_sweep.py` — kept, but marked **NO LONGER RUNNABLE**. Its objective
  was circular and every number it produced was an artefact; the story is why it
  stays.
- `migrations/000_schema.sql` (v1.1) — regenerated. **Apply this file and nothing
  else:** replaying 001–016 on top now fails, because 003 creates an RPC over
  `vector_causal_summary` and 016 dropped it. Verified against a clean Postgres 16
  + pgvector database — reproduces production exactly at 10 tables, 106 columns,
  6 functions.
- `docs/ARCHITECTURE.md`, `docs/guides/RUNBOOK_…`, `README.md`, `.env.example`,
  `eval/README.md`, `experiments/README.md` — five legs became four, SPECTER2 is
  recorded as abandoned rather than pending, and the embedding section reflects
  three 1024-dim vectors.

### Removed
- `embed_specter2_backfill.py` and `experiments/run_specter2_ab.sh` — both drove
  columns and a flag that no longer exist. `embed_specter2_model.py` stays: it is a
  pure encoder with no database coupling and `train_relevance_gate.py` still uses it.

### Added
- Recorded here rather than in the README: 1,786 papers have all three passes but
  no `vector_abstract`, so the strongest leg cannot see 16% of the corpus.
  `embed_abstract.py` fixes that with no LLM cost and lifts the fully-complete set
  from 9,678 to ~11,464.

### Verified
Every Python file compiles; `server.py` imports, boots, and answers `/health` 200
with the banner showing four legs; `fuse_scores` exercised on synthetic legs;
`000_schema.sql` round-tripped through a real Postgres.

## [1.1.0] — 2026-08-22 — Schema bootstrap

### Added
- `migrations/000_schema.sql` — the missing starting point. Migrations 001–014
  only `ALTER` the core tables; none `CREATE` them, because the original schema
  was built by hand in the Supabase dashboard and never captured. Applying `001`
  to a fresh project failed with `relation "papers" does not exist`, which made
  the documented setup impossible to follow.

  Read back out of the live database (Postgres 17.6, pgvector 0.8.0), not
  reconstructed. Covers the `vector` and `pg_trgm` extensions, all ten tables,
  every index (HNSW on the two retrieval spaces, GIN full-text and trigram on
  `papers`), the RLS posture, and the nine retrieval/utility RPCs.

  **Verified end to end:** applies to an empty Postgres 16 + pgvector database
  under `ON_ERROR_STOP=1`; all thirteen numbered migrations then apply cleanly on
  top; and the result matches production exactly — 10 tables, 112 columns, 9
  project functions.

  Carries forward the two production column comments, including the one
  recording that `embeddings.vector_p3` is stale as of 2026-07-29 and must be
  recomputed.

### Changed
- `migrations/README.md` — rewritten around the apply order, with the numbered
  migrations reframed as the change history rather than the setup path.

### Excluded deliberately
- The `papers/pass_*/embeddings_backup_2026_07_04` tables and their `*_backup()`
  RPCs. They are an operational snapshot from a re-ingest, not schema.

## [1.0.2] — 2026-08-22 — Make the setup instructions true

Audited by actually doing it: built a clean venv, installed only what
`requirements.txt` listed, and booted the server.

### Fixed
- `requirements.txt` (v1.1) — was missing six packages the code imports:
  `rapidfuzz`, `spacy`, `pandas`, `openpyxl`, `pytest`, and `httpx`/`pydantic`/
  `numpy` (which happened to arrive transitively). The two that matter most are
  `rapidfuzz` and `spacy`: `grounding_check.py` wraps both in `try/except` and
  **silently degrades** the pass-1 hallucination guard to exact-substring
  matching when they are absent, so a short install list quietly weakened
  extraction quality rather than failing. `pandas` is imported lazily inside the
  CSV export in `eval/stress_test_base.py`, so the stress suite ran and then
  crashed at the end — taking `run_checks.sh` with it, since that parses the CSV.
  Also removed `flask` and `flask-cors`, which nothing has imported since the
  Flask server was replaced by FastAPI. Every addition verified to install and
  import in a clean venv.
- `README.md` §7 — the first `uvicorn` start blocks on a ~1.3 GB HuggingFace
  download and prints `Loading embedding model (first request only)...`, which is
  a stale message: `PUZZLE_PRELOAD_EMBED` defaults to `on`, so the model loads in
  the lifespan hook at boot, not on first request. It reads as a hang. Documented,
  with the opt-out.

### Added
- `README.md` §7 — a "What you can actually run" table. The front end runs
  standalone on the dev fixtures; the backend boots but needs a populated corpus
  to answer `/query`; the benchmarks need both. Without this a reader who follows
  the setup steps concludes the project is broken.

### Known gap
- `migrations/` contains no schema bootstrap: every file `ALTER`s `papers`,
  `pass_1`, `pass_2`, `pass_3` and `embeddings`, but nothing `CREATE`s them, so
  the migrations cannot be applied to a fresh Supabase project. A dumped
  `000_schema.sql` is the fix.

## [1.0.1] — 2026-08-22 — README screenshots

### Changed
- `web/lib/devMock.ts` — rebuilt the `p3` (Structural) fixture. Every row used to
  inherit `mk()`'s single default `whyMatched` string, so five results rendered
  five identical analogy sentences; and because every row was `crossDomain: true`,
  the Field Bridge card had no query-field anchor and rendered a bare arrow with
  no source field. The fixture is now one same-field anchor plus four cross-domain
  bridges, each carrying its own analogy text, `neutralInput`/`neutralOutput`,
  `systemDynamics` and `structuralPrinciple` — the shape a real structural query
  returns. This is a dev-only fixture (tree-shaken out of production builds by the
  `NODE_ENV` guard) and no product logic changed. Verified with `tsc --noEmit`.
- `README.md` §2 rewritten. The results screenshot previously showed **Fused**
  mode, whose fixture is deliberately built to trigger the weak-match collapse and
  the topical-fit hint — so it rendered one visible result under a banner saying
  the question belonged in a different mode, which read as the tool finding
  nothing. It now shows Structural mode with all five results visible.
- `docs/images/results.png` replaced; `docs/images/graph.png` added (the bridge
  graph view, which shows field reach more directly than a ranked list).

## [1.0.0] — 2026-08-22 — Public repository

First public release. This repository is a curated extract of a private working
repository (125 commits, 2026-05-29 → 2026-07-31). It contains the pipeline,
the retrieval service, the front end, the migrations, the evaluation harnesses,
and the measurement write-ups. It deliberately does not contain the private
research trail, run artifacts, or outreach material.

### Added
- `README.md` — rewritten as a front door for readers who have never seen the project.
- `LICENSE` — MIT.
- `.env.example` — every environment variable the code reads, documented.
- `docs/images/` — screenshots of the landing page, search entry, and results
  screen, captured from the Next.js app running against `web/lib/devMock.ts`.
- `tests/conftest.py` — puts the repository root on `sys.path` so the suite runs
  from `tests/` while the modules stay flat at the root.
- Per-directory `README.md` files for `eval/`, `tests/`, `scripts/`,
  `experiments/`, `data/`, `models/`, and `migrations/`.

### Changed
- `eval/` — the evaluation harnesses (`stress_test.py`, `stress_test_base.py`,
  `weight_sweep.py`, `cocitation_weight_sweep.py`) moved out of the repository
  root into their own directory. They import each other as siblings, so they
  moved as a group and their imports are unchanged.
- `tests/` — the three unit-test files moved out of the root.
- `run_checks.sh` (v1.1) and `experiments/run_*.sh` — invocation paths updated
  for the two moves above (`python stress_test.py` → `python eval/stress_test.py`,
  `python test_score_degeneracy.py` → `python scripts/test_score_degeneracy.py`).
  Every one of these scripts already `cd`s to the repository root first, so the
  new paths resolve identically.
- `docs/` — `ARCHITECTURE.md`, `OPERATIONS.md`, `DEPLOY.md` and `PRODUCT.md`
  moved from the root into `docs/`. Five measurement write-ups were promoted
  from the private decision log into `docs/research/`; three how-to documents
  into `docs/guides/`.
- `web/lib/supabase.ts` (v1.1) — the Supabase project URL and publishable key
  were inlined in source as fallbacks. They are public-by-design values and
  were never a security hole, but an inlined key cannot be rotated without a
  code change and reads like a leak to anyone skimming the repository. Both now
  come from the environment only, with a console warning when unset.
  **Deployment note:** set `NEXT_PUBLIC_SUPABASE_URL` and
  `NEXT_PUBLIC_SUPABASE_ANON_KEY` in the hosting provider's environment, or
  sign-in and search history will be disabled.
- **Personal email removed from source.** A personal address was hard-coded as the
  OpenAlex "polite pool" contact in `ingest.py`, `lookup_concepts.py`,
  `scripts/currency_check.py`, `scripts/domain_pilot_ingest.py`,
  `eval/cocitation_weight_sweep.py` and
  `experiments/backfill_paper_metadata.py`. All six now read `OPENALEX_MAILTO`
  from the environment. Leaving it unset is fine — OpenAlex requests still work,
  just on the shared rate limit instead of the polite pool.
- **Named researchers anonymised.** `experiments/match_fidelity_judge.py` (v1.2),
  `experiments/prompt_sensitivity.py`, `verify_hook.py`,
  `scripts/currency_check.py` and `migrations/008_add_provenance_and_logs.sql`
  referenced real researchers by name as the subjects of private correspondence
  ("gave an interesting-but-missed reply"). They are now "Expert A" / "Expert B" /
  "Expert C". The method is the reusable part; the identities were not ours to
  publish. **If you re-run `match_fidelity_judge.py`, update your local
  `final10.json` to match the renamed calibration cases.**
- `.gitignore` — rewritten and grouped by category; now also excludes local
  agent tooling (`.claude/`, `.agents/`, `.superpowers/`, `.mcp.json`).

### Removed
- **Third-party personal data.** `CONTACT_TRACKER.md`, `CONTACT_candidates.csv`,
  `CONTACT_candidates.xlsx`, `candidates.json`, `vet_professor.py`,
  `run_vetter.sh`, `scripts/preflight_professors.py` and
  `experiments/outreach_pipeline.py` held names, institutions and grant numbers
  for named researchers. None of it belongs in a public repository.
- **Vendored agent skills** — 468 tracked files under `.agents/` and
  `web/.agents/` that were third-party tooling, not project source. They
  dominated the file count and the language statistics.
- **Fabricated testimonials** — `web/components/Testimonials.tsx` contained
  invented endorsement quotes attributed to named people at real institutions.
  The component was not imported by any page. Removed rather than kept as dead
  code.
- **Run artifacts and large binaries** — experiment output dumps
  (`raw_cocit_*.json`, `*_results.json`, ~148 run/log/npz files), local SQLite
  verdict databases, the vector cache, and two video files totalling 152 MB.
  All regenerable; none is project source.
- **Superseded code** — one-off cascade migration/backup/rollback scripts and
  `frontend.html`, a single-file prototype superseded by `web/`.
- `web/research/design-intelligence.md` — an 84 KB internal design research dump.

### Security
- The private repository's first commit contained a `.env` file with live
  credentials. Those keys have been rotated. This repository starts from a
  clean history and has never contained them.
