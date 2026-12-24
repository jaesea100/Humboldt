"""Notation-sensitive retrieval over a versioned Lean declaration corpus."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from fresh_index import digest_file


def top_positive(scores, ids, limit):
    """Select highest positive scores with stable ID ordering at the cutoff."""
    eligible = np.flatnonzero(scores > 0)
    if len(eligible) > limit:
        cutoff = np.partition(scores[eligible], -limit)[-limit]
        above = eligible[scores[eligible] > cutoff]
        tied = eligible[scores[eligible] == cutoff]
        needed = limit - len(above)
        eligible = list(above) + sorted(tied, key=lambda i: ids[i])[:needed]
    return sorted(eligible, key=lambda i: (-float(scores[i]), ids[i]))


def build_lexical_index(corpus_path: Path, output: Path, *, source: str, license_id: str):
    if output.exists():
        raise FileExistsError(output)
    source_hash = digest_file(corpus_path)
    with corpus_path.open(encoding="utf-8") as f:
        records = list(map(json.loads, f))
    ids = [row["_id"] for row in records]
    if not ids or len(ids) != len(set(ids)) or any(not row["text"].strip() for row in records):
        raise ValueError("Invalid declaration corpus")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, dtype=np.float64)
    matrix = vectorizer.fit_transform(row["text"] for row in records)
    output.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(output / "matrix.npz", matrix, compressed=True)
    vocabulary = {term: int(index) for term, index in vectorizer.vocabulary_.items()}
    with (output / "vocabulary.json").open("x",encoding="utf-8") as f:
        json.dump(vocabulary, f, ensure_ascii=False, separators=(",", ":"))
    np.save(output / "idf.npy", vectorizer.idf_, allow_pickle=False)
    if digest_file(corpus_path) != source_hash:
        raise RuntimeError("Corpus changed during lexical index build")
    metadata = {"format":1,"method":"char_tfidf_3_5","source":source,"license":license_id,
                "corpus_sha256":source_hash,"count":len(ids),"features":matrix.shape[1],
                "files":{name:digest_file(output/name) for name in ("matrix.npz","vocabulary.json","idf.npy")}}
    with (output / "manifest.json").open("x",encoding="utf-8") as f:
        json.dump(metadata,f,indent=2)
    return metadata


class LeanLexicalIndex:
    def __init__(self, corpus_path: Path, index_path: Path, *, matrix_layout: str = "csr"):
        if matrix_layout not in ("csr", "csc"):
            raise ValueError("Unsupported lexical matrix layout")
        self.metadata = json.loads((index_path / "manifest.json").read_text())
        if self.metadata.get("format") != 1 or self.metadata.get("method") != "char_tfidf_3_5":
            raise ValueError("Unsupported Lean lexical index")
        if digest_file(corpus_path) != self.metadata["corpus_sha256"]:
            raise ValueError("Lean corpus differs from index")
        for name in ("matrix.npz","vocabulary.json","idf.npy"):
            if digest_file(index_path/name) != self.metadata["files"][name]:
                raise ValueError(f"Lean index artifact changed: {name}")
        with corpus_path.open(encoding="utf-8") as f:
            self.records = list(map(json.loads,f))
        self.ids = [r["_id"] for r in self.records]
        if len(self.ids) != len(set(self.ids)) or len(self.ids) != self.metadata["count"]:
            raise ValueError("Lean declaration IDs mismatch")
        self.matrix = sparse.load_npz(index_path / "matrix.npz").asformat(matrix_layout)
        vocabulary=json.loads((index_path/"vocabulary.json").read_text())
        idf=np.load(index_path/"idf.npy",allow_pickle=False)
        if (self.matrix.shape!=(len(self.ids),len(vocabulary)) or idf.shape!=(len(vocabulary),)
                or sorted(vocabulary.values())!=list(range(len(vocabulary)))
                or not np.isfinite(self.matrix.data).all() or not np.isfinite(idf).all()):
            raise ValueError("Invalid lexical index dimensions or values")
        self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(3,5),lowercase=False,vocabulary=vocabulary)
        self.vectorizer.idf_=idf

    def query(self, proof_state: str, *, limit: int = 20):
        if not proof_state.strip() or not 1 <= limit <= 100:
            raise ValueError("Invalid proof state or limit")
        query=self.vectorizer.transform([proof_state])
        scores=(self.matrix @ query.T).toarray().ravel()
        # Only declarations sharing indexed features receive a positive score.
        # Avoid arbitrary zero-score suggestions when the query has no overlap.
        order=top_positive(scores,self.ids,limit)
        return [(self.records[i],float(scores[i])) for i in order]


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",required=True)
    parser.add_argument("--license",required=True)
    args=parser.parse_args()
    print(json.dumps(build_lexical_index(args.corpus,args.output,source=args.source,license_id=args.license),indent=2))


if __name__=="__main__":main()
