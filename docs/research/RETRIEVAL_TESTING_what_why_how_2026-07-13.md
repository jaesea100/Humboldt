<!--
  RETRIEVAL_TESTING_what_why_how_2026-07-13.md
  v1 (2026-07-13) — Synthesis of the retrieval-evaluation question across the whole repo,
  written to answer "what / why / how should we be testing to improve retrieval," and to
  ship the human-review worksheet that answers it. Consolidates: EVAL_SCHEMA_gold_benchmark
  _2026-07-06, PLAN_corpus_test_and_tweak_roadmap_2026-07-06 (Task D), RESEARCH_ranking_and_
  corpus_bias_grounding_2026-07-05, RESULTS_representation_diagnostics_2026-07-05, and the
  injection-gate / domain-cap / recall-probe memories. Nothing here invents a gold label.
-->

# What / why / how we should be testing to improve retrieval (2026-07-13)

**One-line answer:** stand up a small, **human-labeled gold benchmark** — 50–100 mechanism
queries, each with per-candidate `relevant` / `mechanism_match` / `mechanism_weight` labels — and
make it the fixed yardstick every retrieval or corpus change is A/B'd against. The worksheet to
collect those labels ships with this doc: `data/runs/gold_review_batch1_2026-07-13.xlsx` (12
queries / 237 real candidates), built by `scripts/build_gold_review_sheet.py`.

---

## 1. Why — every retrieval test we have runs on ground we don't trust

Puzzle's whole claim is *cross-domain mechanism transfer*: return a paper from a distant field that
shares the query's **causal structure**, not its vocabulary. Genuine matches sit at cosine ~0.44–0.47
(*below* same-domain ~0.78–0.84) **by design** (`README.md` §2). That has a brutal consequence for
testing: **no cheap proxy can tell a real cross-domain analog from topical noise at that cosine.**
The signal we care about is precisely the signal that looks weak to any generic scorer.

Concretely, every evaluation the project has leaned on is compromised for this question:

| Test we have | What it measures | Why it can't answer "is retrieval good?" |
|---|---|---|
| Stress suite (`stress_test.py`, 28 queries, mech-acc 0.929) | LLM-judged mechanism accuracy on a fixed 28-case set | Narrow; and the **LLM judge proved untrustworthy twice** (`EVAL_SCHEMA` preamble). Tuned against for months → overfit risk. |
| Blind A/B (`data/runs/blind_ab.json`) | Old-vs-new corpus win/lose | Also an LLM proxy; aggregate win/lose, no per-item P@k / NDCG. |
| Domain-cap A/B (`RESEARCH_ranking…` §4) | cross-domain score vs cap | Judged on the same 28-case harness — a proxy again. |
| Injection gate ([[puzzle-injection-gate-result]]) | can the *representation* place a guaranteed twin? | Yes (17/17 in top-100) — but that's a synthetic twin, not "are real corpus analogs good." |
| Recall probe (`experiments/recall_probe.py`) | do real analogs surface for `final10`? | 1/10 hit — but with no human ground truth we can't tell "analogs missing" from "analogs mis-labeled by the judge." |

Four independent investigations on 2026-07-05/06 converged on the same conclusion
(`PLAN_corpus_test_and_tweak_roadmap`): **representation and ranking are not the near-term
bottleneck — corpus content and labeling quality are.** The two display-layer levers are exhausted
(reranker closed as net-negative `STAGE1_reranker_spec`; domain cap confirmed load-bearing, do **not**
loosen). The open work is corpus-side: Task A (mechanism keyword gate), Task B (resopt
reclassification), Task C (targeted ingest of thin-and-queried family×domain cells).

**But you cannot evaluate a corpus change with a proxy you've already caught lying twice.** Ship Task
A and measure it on the stress suite and you've A/B'd a corpus edit against an LLM judge of unknown
bias — the exact trap the roadmap names. The gold benchmark is the *only* thing that lets Tasks A–C
be judged on solid ground. That is the reason to build it now, and it's why it's human-labeled: the
one distinction the product lives or dies on is one no automated judge reliably makes —

> **`relevant`** (topically on-point at all) **vs `mechanism_match`** (same *abstract mechanism*,
> not just same topic). A topically-relevant-but-structurally-different paper is `relevant: true,
> mechanism_match: false` — and it must score differently, because surfacing it *instead of* a real
> structural twin is exactly the failure mode Puzzle exists to avoid.

A keyword/embedding proxy conflates those two. A human separates them. That separation *is* the test.

---

## 2. What — the thing we're actually measuring

A gold set of **50–100 queries** spanning all 10 mechanism families. For each query, a human labels
the candidates Puzzle actually returned:

- `is_cross_domain` (yes/no) — different field than the query's home domain? (cross-domain is the product)
- `relevant` (yes/no) — on-point / comparable system at all? (did retrieval land somewhere sane)
- `mechanism_match` (yes/no) — **same abstract causal structure**, not just same topic (the strict judgment)
- `mechanism_weight` (0–5) — if matched, how meaningful/surprising is the analogy (feeds graded NDCG)

Those labels drive the metrics that already exist and are unit-tested in
`scripts/eval_mechanism_metrics.py`:

- **Standard IR:** `precision_at_k`, `recall_at_k`, `hit_at_k`, `average_precision` (→ MAP), `ndcg_at_k`
- **Mechanism-specific (the ones that matter):** `mechanism_hit_at_k`, `mechanism_precision_at_k`,
  `mechanism_ndcg_at_k` (graded by `mechanism_weight`) — computed over the `mechanism_match` subset only
- **Reliability:** `cohen_kappa` (2 raters) / `krippendorff_alpha` (2–3+) on the double-labeled overlap,
  so the gold set's own trustworthiness travels with every number it produces

The headline number to move over time is **`mechanism_precision@k`** and **`mechanism_ndcg@k`** on the
surfaced top-k — "of what we actually show the user, how much is a genuine cross-domain structural
match, and is it ranked high." Standard `precision@k` / MAP ride along as the looser "did we land in
the right neighborhood" signal.

**Scope caveat (recall):** this batch labels the **top-k the app surfaces** (post domain-cap), so it
measures *precision* of what users see. It does **not** by itself measure whether a real analog exists
in the corpus but was never surfaced — that's the corpus-density question (roadmap Task C) and needs a
different instrument (wider pools / known-item probes), noted here so the two aren't conflated.

---

## 3. How — the workflow, tooling, and guardrails

```
seed queries (gold_seed_queries_2026-07-06.json, 12 families)
  → build_gold_review_sheet.py  → live POST /query top_k=20 per query
     → gold_review_batch1_2026-07-13.xlsx   [Instructions | Review | Reliability tabs]
        → 2 humans annotate the yellow columns (split queries; both do the Reliability set)
           → gold_sheet_to_json.py  → gold JSON + P@k / mechanism-P@k / MAP
              → eval_mechanism_metrics.py  → NDCG / mechanism-NDCG / Cohen κ
```

**The worksheet (`data/runs/gold_review_batch1_2026-07-13.xlsx`)** — ready to annotate now. Four tabs:
- *Instructions* tab: the task, the `relevant` ≠ `mechanism_match` rule, per-column fill rules, the
  consistency rules, and the **two-person workflow** (below).
- *Rubric & Examples* tab (keep open while labeling): the `mechanism_match` decision rule (the
  "skeleton test" — strip the nouns, compare the causal shape), the 0–5 `mechanism_weight` scale with
  anchors, and 4 worked examples showing a `relevant`-yes/`mechanism`-no false positive explicitly.
- *Review* tab: one dark banner per query, then its 20 ranked candidates. Grey = machine context
  (rank, paper_id, domain, mechanism_family, fused/P2/P3 scores, title, abstract). **Yellow =
  human's job** (the four judgments + annotator_id + notes), with yes/no and 0–5 dropdowns enforced.
- *Reliability* tab: the ~20% of queries both annotators must independently label, for κ/α.

**Two-person cohesion protocol** (the guard against silent label drift — the failure mode that makes
two people's labels un-poolable): each person works in **their own copy**; both **calibrate on query
s01 together first** (label it independently, compare row-by-row, agree the reading) *before* splitting
s02–s12; both independently label the Reliability set for the overlap. Then measure agreement:
`gold_sheet_to_json.py --xlsx copyA.xlsx --compare copyB.xlsx` prints Cohen's κ on `relevant` and
`mechanism_match` and warns if κ < 0.6 (reconcile the guideline and re-label — do not average).

**Re-generate or extend it** (server up — see the local-run recipe in memory `puzzle-local-server-run`:
`~/puzzle-venv/bin/python -m uvicorn server:app` with `PUZZLE_REQUIRE_AUTH=off PUZZLE_PRELOAD_EMBED=on`):
```
~/puzzle-venv/bin/python scripts/build_gold_review_sheet.py \
    --seeds data/runs/gold_seed_queries_2026-07-06.json --top-k 20 \
    --out data/runs/gold_review_batchN.xlsx
```
`--template` previews the layout with no server; `--limit N` does the first N queries.

**Score a filled sheet:**
```
~/puzzle-venv/bin/python scripts/gold_sheet_to_json.py \
    --xlsx data/runs/gold_review_batch1_2026-07-13.xlsx --metrics --k 5 10 \
    --out data/runs/gold_labeled_batch1.json
```

**Guardrails (non-negotiable, from roadmap §4):**
1. **No LLM — Claude included — produces a gold label.** Claude may *propose query phrasings* (the 12
   seeds are proposals); it may not decide which papers are matches. The scripts only *build* and
   *read* the sheet; every judgment column is human-written.
2. **Judge blind to the score.** Instructions tell annotators not to use `fused_score`/`score_p3` to
   decide — knowing the model's confidence biases the label. Grade the paper, then sanity-check.
3. **Two annotators + overlap.** Report κ/α alongside any retrieval number. If κ is low, the labels
   aren't yet trustworthy enough to A/B a corpus change against — fix the annotation guide first.
4. **Freeze the query set before using it as a yardstick.** Growing 12 → 50–100 is human curation;
   once frozen, the same set A/Bs Task A, Task B, Task C so results are comparable across changes.

---

## 4. Where this plugs into the roadmap

- Unblocks **Task A / B / C** of `PLAN_corpus_test_and_tweak_roadmap_2026-07-06`: each becomes a
  before/after on `mechanism_precision@k` over the frozen gold set instead of a proxy win/lose.
- Complements the **relevance-gate spot-check** (`scripts/sample_verdicts_for_review.py`), which tests
  a *different* thing (does the ingest-time LLM relevance judge agree with a human — Cohen κ on
  YES/NO). Both are human-in-the-loop guardrails; this one grades *retrieval output*, that one grades
  *ingest filtering*.
- The 12-query batch is the pilot. Expand toward 50–100 (curate more phrasings per thin family —
  hierarchical_load, oscillatory, diffusion, network are the corpus soft spots per `ARCHITECTURE.md`
  §2) before treating aggregate numbers as a stable baseline.

Related memory: [[puzzle-injection-gate-result]], [[puzzle-domain-cap-loadbearing]],
[[puzzle-threshold-resopt-phrase-scoping]], [[puzzle-ranking-corpus-bias-grounding]],
[[puzzle-local-server-run]].
