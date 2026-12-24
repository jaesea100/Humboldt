"""Oracle facet diagnostic, not an automatic extractor or cross-field test."""
import ast
import csv
import hashlib
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

root = Path("data/SOLVENT")
facet_file = root / "annotations_label-level_cscw50_researchers.csv"
pairs_file = root / "gold_analogy_pairs_with-explanations.csv"
prior = json.loads((root / "tfidf_dev_results.json").read_text())
def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

rows = read_rows(facet_file)
docs = {r["paperID"]: r for r in rows}
ids = sorted(docs)
if len(ids) != 50 or len(rows) != 50 or set(ids) != set(prior["dev_query_ids"] + prior["reserved_query_ids"]):
    raise ValueError("unexpected IDs")
pairs = read_rows(pairs_file)
relevant = {pid: set() for pid in ids}
seen = set()
for row in pairs:
    a, b = row["doc1"], row["doc2"]
    if a not in docs or b not in docs or a == b or tuple(sorted((a, b))) in seen:
        raise ValueError("invalid pair")
    seen.add(tuple(sorted((a, b))))
    relevant[a].add(b)
    relevant[b].add(a)
if len(seen) != 259:
    raise ValueError("unexpected pair count")
def words(row, field):
    value = ast.literal_eval(row[field])
    if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
        raise ValueError("invalid or empty tokens: " + row["paperID"])
    return " ".join(value)

result = {"scope": "25 dev queries in a 50-paper closed pool; same candidates and pair labels as TF-IDF probe", "caveats": "Manual oracle facets are unavailable at inference. SOLVENT mechanism labels may describe research methods, not causal processes. Curated partly model-assisted positives; other pairs unlabeled. Same-field, no cross-field validation.", "facet_sha256": hashlib.sha256(facet_file.read_bytes()).hexdigest(), "pair_sha256": hashlib.sha256(pairs_file.read_bytes()).hexdigest(), "views": {}}
for name, field in (("full_tokens", "abstract_tokens"), ("human_mechanism_tokens", "mechanism_tokens")):
    matrix = TfidfVectorizer(stop_words="english").fit_transform([words(docs[pid], field) for pid in ids])
    scores = (matrix @ matrix.T).toarray()
    index = {pid: i for i, pid in enumerate(ids)}
    per = []
    for qid in prior["dev_query_ids"]:
        targets = relevant[qid]
        if not targets:
            continue
        i = index[qid]
        rank = sorted((p for p in ids if p != qid), key=lambda p: (-float(scores[i, index[p]]), p))
        hits = sum(p in targets for p in rank[:10])
        per.append({"query": qid, "known_count": len(targets), "known_hits_at_10": hits, "known_recall_at_10": hits / len(targets), "top10": rank[:10]})
    result["views"][name] = {"evaluable_queries": len(per), "mean_known_hits_at_10": sum(x["known_hits_at_10"] for x in per)/len(per), "mean_known_recall_at_10": sum(x["known_recall_at_10"] for x in per)/len(per), "per_query": per}
out = root / "human_facet_tfidf_dev_results.json"
out.write_text(json.dumps(result, indent=2) + "\n")
for name, metrics in result["views"].items():
    print(name, {k: v for k, v in metrics.items() if k != "per_query"})
print("wrote", out)
