# experiments/ — one hypothesis, one script

Each file here tests a single hypothesis and is kept whether or not the answer
was the one hoped for. Several of the negative results in `docs/research/`
started as a script in this directory.

**Python probes**

| File | Question it answers |
|---|---|
| `recall_probe.py` | What is recall@k for a given retrieval configuration? |
| `collapse_test.py` | How much signal does the domain-neutral collapse actually destroy? |
| `injection_test.py` | If the correct answer is injected into the candidate pool, does ranking surface it? (It did not — the bottleneck was ranking, not representation.) |
| `localize_test.py` | Where in the pipeline does a known-good match get lost? |
| `title_selfmatch_diagnostic.py` | Sanity floor: can the system retrieve a paper given its own title? |
| `kconsensus_test.py` | Does K-way consensus separate real analogies from surface traps? |
| `triple_test.py` | Three-way structural comparison probe. |
| `funnel_survival.py` | Survival rate of a candidate through each pipeline stage. |
| `prompt_sensitivity.py` | How much does extraction output move under prompt paraphrase? |
| `graph_feature_test.py` | Do citation-graph features add signal to ranking? |
| `match_fidelity_judge.py` | LLM judge for match fidelity — and the harness that showed why judges are not trustworthy here. |
| `mechanic_extract.py` | Mechanism-extraction variant probe. |
| `backtest_role_eligibility.py` | Backtest of a pass-1 sentence-role eligibility rule. |
| `backfill_paper_metadata.py` | Backfills OpenAlex metadata for papers ingested before the schema grew. |

**Shell A/B harnesses** — each boots the server twice with different flags and
diffs the stress-suite result. `run_qnorm_ab.sh`, `run_qnorm_blend_sweep.sh`,
`run_domaincap_ab.sh`, `run_stage1_ab.sh`, `diag_recall.sh`, `diag_qnorm.sh`.
(`run_specter2_ab.sh` was removed 2026-08-23 with the `PUZZLE_EMBED_MODEL` flag.)

Output files (`*.json`, `*.csv`) are gitignored — they are run artifacts, not
source. Re-run the script to regenerate.
