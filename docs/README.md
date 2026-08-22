# docs/

| File | What it is |
|---|---|
| `ARCHITECTURE.md` | How the system works end to end: pipeline stages, the ten mechanism families, the embedding spaces, the retrieval and fusion logic, and the full environment-flag reference. |
| `OPERATIONS.md` | Day-to-day commands: running the passes, adding a domain, re-embedding, running the checks. |
| `DEPLOY.md` | Deployment notes (Railway backend, static front end). |
| `PRODUCT.md` | Product brief: who it is for, what success looks like, design principles and anti-references. |
| `guides/` | How-to and reference: the full ingest→embed runbook, the ontology explainer for the three families that genuinely blur, and the demo question set. |
| `research/` | **The measurement write-ups.** Each states its question, its basis, and the condition that would falsify it, before giving any number. |
| `images/` | README screenshots. |

## Reading order for `research/`

1. `RETRIEVAL_TESTING_what_why_how_2026-07-13.md` — why the evaluation method changed.
2. `RESULTS_crossfield_representation_2026-07-29.md` — the degeneracy finding, and raw abstracts beating both collapsed representations.
3. `RESULTS_ranking_interventions_2026-07-29.md` — two ranking fixes that both failed.
4. `RESULTS_fusion_weights_cocitation_2026-07-30.md` — the co-citation benchmark, and what it said about the shipped weights.
5. `MEASUREMENT_RESULTS_ml_relevance_gate_phase2_2026-07-06.md` — the trained relevance gate that replaced a keyword filter.
