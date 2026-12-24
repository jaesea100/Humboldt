"""Frozen LeanDojo-derived test queries for premise candidate generation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from fresh_index import digest_file
from embed_query import MODEL, REVISION


ROOT = Path(__file__).parent / "data/LeanPS"
SOURCE = ROOT / "source"
HASHES = {
    "corpus.jsonl": "a2aa8972a6d5b6df93734b0d19fd9a21f60e21114c71073e7025f7f36a4725b6",
    "queries.jsonl": "f73dad995524d63c500119056e7b09a385bb545341fa57a59df0f8fc84614aed",
    "test.jsonl": "f4002c8382b2e71d4fa282edeb82e3026b5be49242a2ddbea21d7059edb8a3b4",
}
PREFIX = "Represent this sentence for searching relevant passages: "


def read_sources():
    for filename, digest in HASHES.items():
        if digest_file(SOURCE / filename) != digest:
            raise ValueError(f"Unexpected source revision: {filename}")
    def read(filename):
        with (SOURCE / filename).open() as f:
            return list(map(json.loads, f))
    corpus = {row["_id"]: row["text"] for row in read("corpus.jsonl")}
    queries = {row["_id"]: row["text"] for row in read("queries.jsonl")}
    labels = defaultdict(set)
    for row in read("test.jsonl"):
        if row["score"] > 0:
            labels[row["query-id"]].add(row["corpus-id"])
    corpus_ids = set(corpus)
    if not set(labels) <= set(queries) or any(not ids <= corpus_ids for ids in labels.values()):
        raise ValueError("Unresolved label IDs")
    return corpus, queries, labels


def ordered(ids, salt):
    return sorted(ids, key=lambda value: sha256(f"{salt}/{value}".encode()).hexdigest())


def make_plan(corpus, queries, labels):
    selected = ordered(labels, "researchlinks-lean-test-v1")[:64]
    positives = set().union(*(labels[q] for q in selected))
    distractors = ordered(set(corpus) - positives, "researchlinks-lean-pool-v1")[:2048]
    return {
        "source": "hcju/leanps@7d07605ffd06738555b3a4ed5edea3beccc7363d",
        "source_hashes": HASHES, "encoder_revision": REVISION,
        "protocol": "64 SHA256-first labeled test proof states, all their recorded positives plus 2048 SHA256-first remaining declarations in a shared candidate pool. No tuning or exclusions after scoring. BGE query prefix, raw declaration text, normalized cosine; char 3-5 gram TF-IDF cosine comparison. Primary MRR; secondary Hit@1/10/50 and mean fraction of labeled premises retrieved. This is a constructed subset, not the complete library or proof success.",
        "query_ids": selected, "candidate_ids": ordered(positives | set(distractors), "researchlinks-lean-order-v1"),
    }


def metrics(order, positive):
    ranks = [i for i, cid in enumerate(order, 1) if cid in positive]
    return {"mrr": 1 / min(ranks), **{f"hit@{k}": int(min(ranks) <= k) for k in (1, 10, 50)},
            **{f"recall@{k}": sum(rank <= k for rank in ranks) / len(positive) for k in (10, 50)}}


def evaluate(plan, corpus, queries, labels):
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ids = plan["candidate_ids"]
    qids = plan["query_ids"]
    texts = [corpus[cid] for cid in ids]
    question_texts = [queries[qid] for qid in qids]
    model = SentenceTransformer(str(MODEL), device="mps", local_files_only=True)
    cache = ROOT / "vectors.npz"
    digest = digest_file(ROOT / "plan.json")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if z["plan_hash"].item() != digest:
                raise ValueError("Embedding cache belongs to another plan")
            docs, query = z["docs"], z["query"]
    else:
        docs = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        query = model.encode([PREFIX + text for text in question_texts], batch_size=16, normalize_embeddings=True)
        with cache.open("xb") as f:
            np.savez_compressed(f, docs=docs, query=query, plan_hash=digest)
    if docs.shape != (len(ids), 1024) or query.shape != (len(qids), 1024):
        raise ValueError("Invalid cached vector dimensions")
    lexical = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    lexical_docs = lexical.fit_transform(texts)
    lexical_query = lexical.transform(question_texts)
    scores = {"bge": query @ docs.T, "tfidf": (lexical_query @ lexical_docs.T).toarray()}
    rows = []
    for i, qid in enumerate(qids):
        row = {"query_id": qid}
        for method, matrix in scores.items():
            order = sorted(range(len(ids)), key=lambda j: (-float(matrix[i, j]), ids[j]))
            row[method] = metrics([ids[j] for j in order], labels[qid])
        rows.append(row)
    summary = {method: {metric: float(np.mean([r[method][metric] for r in rows]))
                        for metric in rows[0][method]} for method in scores}
    return {"plan_hash": digest, "summary": summary, "rows": rows,
            "candidate_count": len(ids), "query_count": len(qids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "score"))
    args = parser.parse_args()
    corpus, queries, labels = read_sources()
    plan = make_plan(corpus, queries, labels)
    plan_path = ROOT / "plan.json"
    if args.command == "freeze":
        with plan_path.open("x") as f:
            json.dump(plan, f, indent=2)
        print(f"Frozen {len(plan['query_ids'])} queries, {len(plan['candidate_ids'])} candidates")
    else:
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Frozen plan changed")
        result_path = ROOT / "results.json"
        if result_path.exists():
            raise FileExistsError(result_path)
        result = evaluate(plan, corpus, queries, labels)
        with result_path.open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
