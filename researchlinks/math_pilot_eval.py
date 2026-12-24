"""Frozen known-target development diagnostic on four inspected math papers."""
import argparse
import json
from pathlib import Path

import numpy as np

from app_v2 import INDEX_PATH
from embed_query import QueryEncoder
from fresh_index import digest_file
from math_search import MathIndex


ROOT = Path(__file__).parent / "data/math/arxiv"
# Ordinals refer to the immutable first pilot.units.jsonl. Stable unit IDs
# resolve those targets in the corrected pilot_v2 index.
QUERIES = [
    ("2110.01489", 12, "When can an equality-equipped collection support quantification using its family of predicates?"),
    ("2110.01489", 23, "How can a recursively specified function on a well ordered domain be extended uniquely?"),
    ("2110.01489", 54, "Can equivalent objects of a category be represented by a smaller category with one representative per isomorphism class?"),
    ("2110.01489", 61, "How can ordinal-valued ranks characterize well-founded relations?"),
    ("2009.02822", 17, "Represent a molecular reaction network with multisets of inputs and outputs at each transition."),
    ("2009.02822", 26, "What ordering of genomic intervals makes intersecting genes incomparable?"),
    ("2009.02822", 29, "Prove how reversing the reference coordinate system reverses the relation between disjoint genes."),
    ("2009.02822", 32, "Construct a total ordering extending the partial order of genomic coordinates."),
    ("2510.17399", 2, "When does regularity under infinite homogeneous subsets rule out maximal almost disjoint collections?"),
    ("2510.17399", 5, "Define a family of infinite subsets whose pairwise intersections are finite and which cannot be enlarged."),
    ("2510.17399", 8, "Prove that the analytic definability class rules out an infinite maximal almost disjoint family."),
    ("2510.17399", 12, "Use projective determinacy to exclude a projectively definable maximal almost disjoint family."),
    ("2609.04246", 1, "How far away from a root of a polynomial confined to the unit disk must one look to find a critical point?"),
    ("2609.04246", 22, "Use a tangent on the concave part of a function and convexity on the ends to bound a piecewise curvature profile."),
    ("2609.04246", 49, "Prove the rigidity of the equality case when a boundary root has no critical points strictly within distance one."),
    ("2609.04246", 54, "How can compactness give a uniform strict bound on critical point distances for roots lying away from the unit circle?"),
]


def plan():
    docs = {r["document"]["document_id"]: r for r in map(json.loads, (ROOT / "pilot.units.jsonl").open())}
    questions = []
    for paper, ordinal, query in QUERIES:
        unit = docs[f"arxiv:{paper}"]["units"][ordinal]
        questions.append({"query": query, "document_id": unit["document_id"],
                          "target_unit_id": unit["unit_id"], "kind": unit["kind"]})
    return {"protocol": "Development-only known-target lookup, 4 queries per inspected paper. All 16 queries included. Rank first passage of designated unit; report MRR and Hit@1/5/10 for all passages and structural-only search. No claims about transfer or held-out performance.",
            "index_sha256": digest_file(ROOT / "pilot_v2.index.npz"),
            "passages_sha256": digest_file(ROOT / "pilot_v2.passages.jsonl"),
            "questions": questions}


def score(frozen):
    index = MathIndex(ROOT / "pilot_v2.index.npz", ROOT / "pilot_v2.passages.jsonl")
    if frozen != plan():
        raise ValueError("Frozen diagnostic inputs changed")
    with np.load(INDEX_PATH, allow_pickle=False) as z:
        metadata = json.loads(z["metadata"].item())
    encoder = QueryEncoder(metadata)
    rows = []
    for question in frozen["questions"]:
        vector = encoder.encode(question["query"])
        scores = index.vectors @ vector
        row = dict(question)
        for name, structural in (("all", False), ("structured", True)):
            eligible = [i for i, passage in enumerate(index.passages)
                        if not structural or passage["kind"] != "section"]
            ranked = sorted(eligible, key=lambda i: (-float(scores[i]), index.ids[i]))
            row[name] = next(rank for rank, i in enumerate(ranked, 1)
                             if index.passages[i]["unit_id"] == question["target_unit_id"])
        rows.append(row)
    summary = {}
    for mode in ("all", "structured"):
        ranks = [row[mode] for row in rows]
        summary[mode] = {"mrr": float(np.mean([1/rank for rank in ranks])),
                         **{f"hit@{k}": sum(rank <= k for rank in ranks) for k in (1, 5, 10)}}
    return {"plan": frozen, "results": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "score"))
    args = parser.parse_args()
    plan_path = ROOT / "pilot_v2.eval_plan.json"
    if args.command == "freeze":
        with plan_path.open("x") as f:
            json.dump(plan(), f, indent=2)
    else:
        result_path = ROOT / "pilot_v2.eval_results.json"
        if result_path.exists():
            raise FileExistsError(result_path)
        result = score(json.loads(plan_path.read_text()))
        with result_path.open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
