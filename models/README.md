# models/relevance_gate/

Per-domain relevance classifiers used by `ingest.py` to decide whether a paper
pulled from OpenAlex is actually about a *mechanism*, rather than a review, a
dataset description, or an off-topic hit that shares a concept ID.

Trained by `train_relevance_gate.py` on BGE-large embeddings of labelled
abstracts. Logistic regression, scikit-learn, ~5 KB per domain.

Measured AUC on held-out data for the three weakest domains: **0.94–0.96**.
Write-up: `docs/research/MEASUREMENT_RESULTS_ml_relevance_gate_phase2_2026-07-06.md`.

`manifest.json` records which model file covers which domain and the metrics
each was accepted on.
