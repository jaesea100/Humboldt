"""Exploratory fixed reciprocal-rank fusion on the frozen Lean diagnostic."""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from fresh_index import digest_file
from lean_premise_eval import ROOT, make_plan, metrics, read_sources


def main():
    corpus, queries, labels = read_sources()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text())
    if plan != make_plan(corpus, queries, labels):
        raise ValueError("Frozen plan changed")
    original = json.loads((ROOT / "results.json").read_text())
    with np.load(ROOT / "vectors.npz", allow_pickle=False) as z:
        if z["plan_hash"].item() != digest_file(plan_path) or original["plan_hash"] != z["plan_hash"].item():
            raise ValueError("Frozen cache mismatch")
        dense = z["query"] @ z["docs"].T
    ids, qids = plan["candidate_ids"], plan["query_ids"]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    docs = vectorizer.fit_transform([corpus[i] for i in ids])
    lexical = (vectorizer.transform([queries[q] for q in qids]) @ docs.T).toarray()
    rows = []
    for i, qid in enumerate(qids):
        fused = np.zeros(len(ids))
        for values, method in ((dense[i], "bge"), (lexical[i], "tfidf")):
            order = sorted(range(len(ids)), key=lambda j: (-float(values[j]), ids[j]))
            if metrics([ids[j] for j in order], labels[qid]) != original["rows"][i][method]:
                raise ValueError("Original baseline does not reproduce")
            for rank, j in enumerate(order, 1):
                fused[j] += 1 / (60 + rank)
        order = sorted(range(len(ids)), key=lambda j: (-fused[j], ids[j]))
        rows.append({"query_id": qid, **metrics([ids[j] for j in order], labels[qid])})
    summary = {metric: float(np.mean([r[metric] for r in rows])) for metric in rows[0] if metric != "query_id"}
    result = {"protocol": "Exploratory equal-weight reciprocal rank fusion, constant 60, specified after baseline scores were opened.",
              "plan_hash": digest_file(plan_path), "summary": summary, "rows": rows}
    with (ROOT / "fusion_results.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
