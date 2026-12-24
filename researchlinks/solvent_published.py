"""Compare Humboldt's abstract encoder against Chan et al. (2018), Study 1, Table 3.
Full public comparison, not a held-out estimate. No model fitting or tuning.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
SOURCE = "https://josephcc.com/static/papers/53236685/paper.pdf"
# K percent, published ALL WORDS, published PURPOSE+MECHANISM
TABLE = [(1,.67,.92),(2,.67,.92),(5,.46,.73),(10,.37,.50),
         (15,.35,.40),(20,.31,.36),(25,.29,.34)]


def measure(ranking, known):
    if not known or len(set(ranking)) != len(ranking) or not known.issubset(ranking):
        raise ValueError("Invalid ranked pairs or labels")
    rows = []
    for k, base, annotated in TABLE:
        n = len(ranking) * k // 100
        ceiling = (len(ranking) * k + 99) // 100
        hits = sum(pair in known for pair in ranking[:n])
        rows.append(dict(percent=k, pairs=n, hits=hits, precision=hits/n,
                         recall=hits/len(known), published_all_words=base,
                         published_purpose_mechanism=annotated,
                         ceiling_precision=sum(p in known for p in ranking[:ceiling])/ceiling))
    return rows


def main():
    import numpy as np
    from embed_query import QueryEncoder
    root = ROOT / "SOLVENT"
    prior = json.loads((root / "tfidf_dev_results.json").read_text())
    def read(name):
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != prior["file_sha256"][name]:
            raise ValueError("Changed source: " + name)
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    papers = read("cscw50_papers-abstracts.csv")
    docs = {row["paperID"]: row["abstract"].strip() for row in papers}
    ids = sorted(docs)
    labels = read("gold_analogy_pairs_with-explanations.csv")
    known = {tuple(sorted((r["doc1"],r["doc2"]))) for r in labels}
    if len(ids) != 50 or len(papers) != 50 or len(known) != 259 or len(labels) != 259:
        raise ValueError("Unexpected SOLVENT release")
    with np.load(ROOT / "humboldt_abstract_index.npz", allow_pickle=False) as index:
        meta = json.loads(index["metadata"].item())
    encoder = QueryEncoder(meta, device="cpu")
    vectors = np.stack([encoder.encode(docs[i]) for i in ids])
    similarities = vectors @ vectors.T
    scores = {(ids[a],ids[b]): float(similarities[a,b])
              for a,b in itertools.combinations(range(len(ids)),2)}
    ranking = sorted(scores, key=lambda p: (-scores[p], p))
    rows = measure(ranking, known)
    report = dict(source=SOURCE, table=3, model=meta["model"], revision=meta["revision"],
                  device="cpu", input_sha256=prior["file_sha256"], pairs=len(ranking),
                  known=len(known), random_expected_precision=len(known)/len(ranking),
                  scope="All public pairs, including prior development data. No fresh holdout.",
                  cutoff="Floor of percent times pair count, with ceiling sensitivity.",
                  rows=rows, ranking=[dict(pair=p, cosine=scores[p], listed=p in known) for p in ranking])
    (root/"published_comparison.json").write_text(json.dumps(report, indent=2)+"\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
