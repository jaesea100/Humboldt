<!--
  MEASUREMENT_RESULTS_ml_relevance_gate_phase2_2026-07-06.md
  Version log:
    v1 (2026-07-06) — Phase 2 backtest results for PLAN_ml_relevance_gate_2026-07-06.md. The
      embedding classifier CLEARS the Phase 2 decision gate on all three weak domains (bge-large arm).
      Phase 3 (integration behind a flag) is unblocked.
-->

# Measurement result — ML relevance gate, Phase 2 backtest: GATE CLEARED (bge-large)

**Verdict: the embedding classifier decisively beats the keyword gate on every weak domain, and is
strongly positive on materials_science (where keywords were anti-discriminative). Phase 3 is
greenlit.**

## Setup

- **Labels:** `data/relevance_verdicts.sqlite`, collected in Phase 1 (this session) — 3,445 real
  LLM relevance verdicts across the 3 weak domains, dedup by `paper_id`, errored rows dropped.
  With the keyword gate removed, these are the *full* candidate set the LLM judged, so the NO class
  is real LLM-confirmed negatives (not the backlog proxy the keyword pilot had to use).
- **Features:** bge-large-en-v1.5 (production embedder), title+abstract, 1024-dim, CPU (MPS
  deadlocked on this workload here — an environment quirk, not a method issue).
- **Model:** `LogisticRegression(class_weight="balanced")`, 5-fold stratified CV, out-of-fold
  predictions. Script: `train_relevance_gate.py`.
- **specter2 arm:** could not run in this environment (`adapters` package absent, no pip). Pending
  as a Jackson-local comparison; not required — bge-large already clears the gate.

## Results (5-fold CV, threshold 0.5)

| domain | n | pos | neg | AUC | TPR (keep YES) | FPR (keep NO) | **discrimination** | keyword baseline | verdict |
|---|---|---|---|---|---|---|---|---|---|
| economics | 681 | 195 | 486 | 0.938 | 0.86 | 0.17 | **+0.693** | +0.113 | ✅ beats (6.1×) |
| materials_science | 1,224 | 196 | 1,028 | 0.964 | 0.90 | 0.12 | **+0.783** | −0.030 | ✅ beats, **positive** |
| mechanical_engineering | 1,540 | 180 | 1,360 | 0.936 | 0.84 | 0.12 | **+0.721** | +0.102 | ✅ beats (7.1×) |

`discrimination = TPR − FPR = keep%(LLM-YES) − keep%(LLM-NO)`, directly comparable to the keyword
gate's keep-rate discrimination (`MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06.md`).

## Reading

- **The gate is cleared.** The plan's Phase 2 bar was: beat the keyword discrimination on every weak
  domain AND be strictly positive on materials_science. Met on all counts — the classifier's
  discrimination (+0.69 to +0.78) is 6–26× the keyword gate's, and materials_science flips from
  −0.030 (keyword) to +0.783 (classifier).
- **AUC 0.94–0.96** means the classifier replicates the DeepSeek relevance judge well — which is the
  whole point: a cheap local model that reproduces the expensive LLM verdict, usable as a pre-LLM
  filter (or eventually a partial LLM replacement).
- **Rejection rate at threshold 0.5** is 0.63 / 0.75 / 0.80 (econ / materials / mech) — high, but with
  TPR 0.84–0.90 it keeps almost all the papers the LLM would keep while dropping most it would reject.
  This is the opposite of the keyword gate, which dropped 40–68% of *good* papers. Phase 3 should
  calibrate this threshold per domain rather than assume 0.5.

## Caveats / follow-ups

- CPU-only + bge-large-only in this run (MPS deadlock; specter2 needs `adapters`). Jackson can add
  the specter2 arm locally for completeness, but it won't change the go/no-go.
- Ground truth is the LLM verdict, so the classifier inherits the LLM's own errors. That's acceptable
  for a *pre-LLM* filter (it only needs to cheaply pre-screen what the LLM would confirm), but if the
  classifier ever *replaces* the LLM, the LLM's error rate becomes the ceiling — out of scope here.
- Volume is ~680–1,540 labels/domain; economics (681) is the thinnest. More Phase 1 dry-run passes
  would firm up economics, but AUC 0.938 there is already solid.

## Next: Phase 3

Add a `mechanism_classifier_threshold` config per domain, wire the trained classifier into
`ingest.py` behind a flag (default off; `PUZZLE_RELEVANCE_GATE` pattern), calibrate the per-domain
threshold, then Phase 4 A/B (`--dry-run` keyword-vs-classifier). Requires persisting a trained model
(the backtest script currently only cross-validates; a `--save` path is the first Phase 3 step).

Related: [[MEASUREMENT_RESULTS_mechanism_keyword_gate_2026-07-06]], PLAN_ml_relevance_gate_2026-07-06.md §Phase 2/3.
