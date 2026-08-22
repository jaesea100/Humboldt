# scripts/ — operational tooling

Run these from the repository root.

| File | What it does |
|---|---|
| `corpus_health_check.py` | Per-domain corpus audit: counts, family distribution, null/degenerate columns. Run after any ingest. |
| `domain_audit.py` | Samples a domain and asks whether its papers are actually about mechanisms. Feeds domain-config tuning. |
| `domain_pilot_ingest.py` / `domain_pilot_analyze.py` | Ingest a small pilot batch for a candidate new field, then measure whether it earned its place. |
| `phrase_inventory.py` | Dumps the distinct canonical phrases per mechanism family — the diagnostic that surfaced the 1.8%-unique degeneracy. |
| `currency_check.py` | Checks how recent the corpus is per domain. |
| `test_score_degeneracy.py` | **Hard gate.** Fails if any two results come back with identical fused scores. Called by `run_checks.sh`. |
| `measure_asr_separation.py` | Measures score separation between a mechanism family and its nearest neighbour. |
| `eval_mechanism_metrics.py` | Shared scoring helpers for the gold-benchmark tooling below. |
| `build_gold_review_sheet.py` | Samples query-result pairs into an .xlsx for a human to score. |
| `gold_sheet_to_json.py` | Reads the scored sheet back into machine-readable ground truth. |
| `sample_verdicts_for_review.py` | Stratified sampling from the logged judge verdicts. |
