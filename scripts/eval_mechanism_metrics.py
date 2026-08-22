#!/usr/bin/env python3
"""
eval_mechanism_metrics.py — pure IR + mechanism-aware metrics for the gold benchmark.

Created 2026-07-06 (PLAN_corpus_test_and_tweak_roadmap Task D / PLAN_mechanism_keyword_gate §3.3).
These are the metrics that will consume the *human* gold labels once the benchmark is annotated —
this module deliberately computes nothing about relevance itself, it only scores a ranked prediction
against a gold set that a human produced. Per the roadmap guardrail (§4), no LLM (Claude included)
generates the gold labels; this file is only the math that reads them.

Everything here is a pure function of (ranked_predicted_ids, gold) — no DB, no network — so the
implementations are verified by the unit tests at the bottom *before* any real gold data exists:

    python3 -m pytest scripts/eval_mechanism_metrics.py -v

Metric groups:
  * standard IR:            precision_at_k, recall_at_k, hit_at_k, average_precision, ndcg_at_k
  * mechanism-specific:     mechanism_hit_at_k, mechanism_precision_at_k, mechanism_ndcg_at_k
                            (§B.1.3 — graded 1-5 by link meaningfulness)
  * annotator reliability:  cohen_kappa (2 raters), krippendorff_alpha (2-3+ raters, nominal)
"""
from math import log2


# ----------------------------------------------------------------------------
# Standard IR metrics.  `gold` is a set/iterable of relevant paper_ids.
# ----------------------------------------------------------------------------

def precision_at_k(ranked, gold, k):
    """Fraction of the top-k predictions that are in the gold set."""
    if k <= 0:
        return 0.0
    gold = set(gold)
    topk = ranked[:k]
    return sum(1 for pid in topk if pid in gold) / k


def recall_at_k(ranked, gold, k):
    """Fraction of the gold set recovered within the top-k predictions."""
    gold = set(gold)
    if not gold:
        return 0.0
    topk = set(ranked[:k])
    return len(topk & gold) / len(gold)


def hit_at_k(ranked, gold, k):
    """1.0 if any gold item appears in the top-k, else 0.0."""
    gold = set(gold)
    return 1.0 if any(pid in gold for pid in ranked[:k]) else 0.0


def average_precision(ranked, gold):
    """Average precision for one query (mean of precision@rank at each relevant hit).

    MAP is just the mean of this over a query set — kept as a separate helper so the caller
    aggregates however it wants.
    """
    gold = set(gold)
    if not gold:
        return 0.0
    hits = 0
    running = 0.0
    for i, pid in enumerate(ranked, start=1):
        if pid in gold:
            hits += 1
            running += hits / i
    return running / len(gold)


def dcg_at_k(ranked, relevance, k):
    """Discounted cumulative gain; `relevance` maps paper_id -> graded relevance (0 if absent)."""
    dcg = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        rel = relevance.get(pid, 0)
        if rel:
            dcg += rel / log2(i + 1)
    return dcg


def ndcg_at_k(ranked, relevance, k):
    """Normalized DCG@k against the ideal ordering of `relevance` (graded)."""
    ideal = sorted(relevance.values(), reverse=True)
    idcg = sum(rel / log2(i + 1) for i, rel in enumerate(ideal[:k], start=1) if rel)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked, relevance, k) / idcg


# ----------------------------------------------------------------------------
# Mechanism-specific metrics (§B.1.3).  These score only the *mechanism-matching*
# subset of gold — the point of Puzzle is genuine cross-domain mechanism transfer,
# not merely topically-relevant papers.
# ----------------------------------------------------------------------------

def mechanism_hit_at_k(ranked, mechanism_gold, k):
    """1.0 if any mechanism-matching gold item is in the top-k."""
    return hit_at_k(ranked, mechanism_gold, k)


def mechanism_precision_at_k(ranked, mechanism_gold, k):
    """Fraction of top-k that are genuine mechanism matches (stricter than plain relevance)."""
    return precision_at_k(ranked, mechanism_gold, k)


def mechanism_ndcg_at_k(ranked, mechanism_weight, k):
    """NDCG@k where the gain is the 1-5 mechanism-meaningfulness weight (§B.1.3).

    `mechanism_weight` maps paper_id -> int in 1..5 (absent => 0 gain).
    """
    return ndcg_at_k(ranked, mechanism_weight, k)


# ----------------------------------------------------------------------------
# Inter-annotator agreement (§B.2) — reported alongside any benchmark comparison
# so the gold set's own reliability travels with the numbers it produces.
# ----------------------------------------------------------------------------

def cohen_kappa(labels_a, labels_b):
    """Cohen's kappa for two annotators over paired nominal labels of equal length."""
    if len(labels_a) != len(labels_b):
        raise ValueError("cohen_kappa: annotator label lists must be the same length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    categories = set(labels_a) | set(labels_b)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pe = 0.0
    for c in categories:
        pa = sum(1 for a in labels_a if a == c) / n
        pb = sum(1 for b in labels_b if b == c) / n
        pe += pa * pb
    if pe == 1.0:
        return 1.0  # both annotators used a single category identically => perfect agreement
    return (po - pe) / (1 - pe)


def krippendorff_alpha(reliability_data):
    """Krippendorff's alpha (nominal metric) via the coincidence-matrix method.

    `reliability_data` is a list of coders, each a list of values aligned by unit; use None for a
    missing rating. Handles 2-3+ coders and missing values. Units rated by fewer than 2 coders are
    ignored (they carry no pairable information), matching Krippendorff's definition.
    """
    n_coders = len(reliability_data)
    n_units = max((len(c) for c in reliability_data), default=0)

    # Coincidence matrix o[value][value] (symmetric), pairs weighted by 1/(m_u - 1).
    o = {}

    def bump(x, y, w):
        o.setdefault(x, {})
        o[x][y] = o[x].get(y, 0.0) + w

    for u in range(n_units):
        ratings = [reliability_data[c][u] for c in range(n_coders)
                   if u < len(reliability_data[c]) and reliability_data[c][u] is not None]
        m = len(ratings)
        if m < 2:
            continue
        w = 1.0 / (m - 1)
        for i in range(m):
            for j in range(m):
                if i != j:
                    bump(ratings[i], ratings[j], w)

    values = sorted(o.keys())
    if not values:
        return 0.0
    n_c = {c: sum(o[c].get(cp, 0.0) for cp in values) for c in values}
    n = sum(n_c.values())
    if n <= 1:
        return 0.0

    obs_disagree = sum(o[c].get(cp, 0.0) for c in values for cp in values if c != cp)
    exp_disagree = sum(n_c[c] * n_c[cp] for c in values for cp in values if c != cp)
    if exp_disagree == 0:
        return 1.0
    return 1.0 - (n - 1) * obs_disagree / exp_disagree


# ============================================================================
# Unit tests — hand-computed expected values. Run: pytest scripts/eval_mechanism_metrics.py -v
# ============================================================================

def _approx(a, b, tol=1e-6):
    return abs(a - b) < tol


def test_precision_recall_hit():
    ranked = ["a", "b", "c", "d"]
    gold = {"a", "c"}
    assert _approx(precision_at_k(ranked, gold, 2), 0.5)   # a in, b out
    assert _approx(precision_at_k(ranked, gold, 4), 0.5)   # 2 of 4
    assert _approx(recall_at_k(ranked, gold, 2), 0.5)      # found a of {a,c}
    assert _approx(recall_at_k(ranked, gold, 4), 1.0)
    assert _approx(hit_at_k(ranked, gold, 1), 1.0)
    assert _approx(hit_at_k(ranked, {"z"}, 4), 0.0)
    assert _approx(precision_at_k(ranked, gold, 0), 0.0)


def test_average_precision():
    # a at rank 1 (P=1.0), c at rank 3 (P=2/3); AP = (1 + 2/3) / 2.
    ap = average_precision(["a", "b", "c", "d"], {"a", "c"})
    assert _approx(ap, (1.0 + 2.0 / 3.0) / 2.0)
    assert _approx(average_precision(["a"], set()), 0.0)


def test_ndcg():
    rel = {"a": 3, "b": 2, "c": 0}
    assert _approx(ndcg_at_k(["a", "b", "c"], rel, 3), 1.0)   # already ideal order
    # reversed: DCG = 0 + 2/log2(3) + 3/log2(4); IDCG = 3 + 2/log2(3)
    dcg = 2 / log2(3) + 3 / log2(4)
    idcg = 3 / log2(2) + 2 / log2(3)
    assert _approx(ndcg_at_k(["c", "b", "a"], rel, 3), dcg / idcg)
    assert _approx(ndcg_at_k(["x"], {}, 3), 0.0)             # no relevant items


def test_mechanism_metrics():
    ranked = ["a", "b", "c", "d"]
    mech_gold = {"a", "d"}                # only a,d are genuine mechanism matches
    assert _approx(mechanism_precision_at_k(ranked, mech_gold, 2), 0.5)
    assert _approx(mechanism_hit_at_k(ranked, mech_gold, 1), 1.0)
    weight = {"a": 5, "d": 1}             # graded 1-5 meaningfulness
    # ranked a..d: DCG = 5/log2(2) + 1/log2(5); IDCG = 5/log2(2) + 1/log2(3)
    dcg = 5 / log2(2) + 1 / log2(5)
    idcg = 5 / log2(2) + 1 / log2(3)
    assert _approx(mechanism_ndcg_at_k(ranked, weight, 4), dcg / idcg)


def test_cohen_kappa():
    assert _approx(cohen_kappa([0, 0, 1, 1], [0, 0, 1, 1]), 1.0)     # perfect
    assert _approx(cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]), -1.0)    # perfect disagreement
    # half agreement, chance-level pe: po=0.5, pe=0.5 -> kappa=0.0
    assert _approx(cohen_kappa([0, 0, 1, 1], [0, 1, 1, 0]), 0.0)


def test_krippendorff_alpha():
    # Perfect agreement -> 1.0
    assert _approx(krippendorff_alpha([[0, 1, 0], [0, 1, 0]]), 1.0)
    # Hand-computed chance-level case (see module history): units (0,0),(0,1) -> alpha 0.0
    assert _approx(krippendorff_alpha([[0, 0], [0, 1]]), 0.0)
    # Missing values are skipped: unit 2 has only one rating, ignored -> still perfect on unit 1
    assert _approx(krippendorff_alpha([[1, 2], [1, None]]), 1.0)


if __name__ == "__main__":
    # Allow `python scripts/eval_mechanism_metrics.py` to self-check without pytest installed.
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
