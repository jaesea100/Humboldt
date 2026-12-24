"""Exploratory SOLVENT closed-corpus known-pair probe, not analogy validation."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from representation import evidence_pass

root = Path("data/SOLVENT")
abstracts_file = root / "cscw50_papers-abstracts.csv"
pairs_file = root / "gold_analogy_pairs_with-explanations.csv"
def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

abstracts = rows(abstracts_file)
pairs = rows(pairs_file)
docs = {r["paperID"]: r["abstract"].strip() for r in abstracts}
if len(docs) != len(abstracts) or len(docs) != 50 or not all(docs.values()):
    raise ValueError("unexpected or duplicate corpus IDs or empty abstracts")
ids = sorted(docs)
indices = {pid: i for i, pid in enumerate(ids)}
relevant = {pid: set() for pid in ids}
undirected = set()
for row in pairs:
    a, b = row["doc1"], row["doc2"]
    if a not in docs or b not in docs or a == b:
        raise ValueError("invalid pair")
    pair = tuple(sorted((a, b)))
    if pair in undirected:
        raise ValueError("duplicate pair")
    undirected.add(pair)
    relevant[a].add(b)
    relevant[b].add(a)
if len(undirected) != 259:
    raise ValueError("unexpected pair count")

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
ordered = sorted(ids, key=lambda pid: digest("solvent-v1:" + pid))
dev, reserved = ordered[:25], ordered[25:]
cue_texts = {}
fallback = 0
for pid in ids:
    evidence = evidence_pass(docs[pid])["evidence"]
    cue_texts[pid] = " ".join(item["text"] for item in evidence)
    if not cue_texts[pid]:
        cue_texts[pid] = docs[pid]
        fallback += 1
views = {"full_abstract": docs, "evidence_cues": cue_texts}
result = {
    "description": "TF-IDF on a 50-paper closed corpus, first 25 SHA256-ordered query IDs only",
    "limitations": "Author-curated and partly model-assisted known pairs; unmatched pairs are unlabeled, not verified negatives. Same-domain, transductive vocabulary; not cross-field or site BGE validation. Query split shares candidates and relationships.",
    "corpus_size": len(ids), "unique_pairs": len(undirected),
    "pair_sources": dict(Counter(r["source"] for r in pairs)),
    "file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (abstracts_file, pairs_file)},
    "dev_query_ids": dev, "reserved_query_ids": reserved,
    "cue_fallback_documents": fallback, "views": {}
}
for name, texts in views.items():
    matrix = TfidfVectorizer(stop_words="english").fit_transform([texts[pid] for pid in ids])
    scores = (matrix @ matrix.T).toarray()
    per_query = []
    for qid in dev:
        targets = relevant[qid]
        if not targets:
            continue
        i = indices[qid]
        ranked = sorted((pid for pid in ids if pid != qid), key=lambda pid: (-float(scores[i, indices[pid]]), pid))
        top10 = ranked[:10]
        hits = sum(pid in targets for pid in top10)
        per_query.append({"query": qid, "known_count": len(targets), "known_hits_at_10": hits, "known_recall_at_10": hits / len(targets), "top10": top10})
    if not per_query:
        raise ValueError("no evaluable dev queries")
    result["views"][name] = {
        "evaluable_queries": len(per_query),
        "mean_known_hits_at_10": sum(x["known_hits_at_10"] for x in per_query) / len(per_query),
        "mean_known_recall_at_10": sum(x["known_recall_at_10"] for x in per_query) / len(per_query),
        "per_query": per_query
    }
output = root / "tfidf_dev_results.json"
output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
for name, scores in result["views"].items():
    print(name, {k: v for k, v in scores.items() if k != "per_query"})
print("cue fallback", fallback, "wrote", output)
