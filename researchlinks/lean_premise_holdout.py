"""Disjoint, frozen large-pool Lean premise retrieval replication."""
import argparse
import hashlib
import json
import os
import tempfile

import numpy as np

from fresh_index import digest_file, model_files
from lean_premise_eval import HASHES, MODEL, PREFIX, REVISION, ROOT, metrics, ordered, read_sources


OUT = ROOT / "holdout"
PLAN = OUT / "plan.json"
RESULT = OUT / "results.json"


def make_plan(corpus, queries, labels):
    development_path = ROOT / "plan.json"
    development = json.loads(development_path.read_text())
    dev_queries = set(development["query_ids"])
    dev_candidates = set(development["candidate_ids"])
    dev_texts = {queries[q] for q in dev_queries}
    eligible = [q for q in labels if q not in dev_queries and queries[q] not in dev_texts
                and not labels[q] & dev_candidates]
    selected = []
    seen_texts = set()
    for q in ordered(eligible, "researchlinks-lean-holdout-v2"):
        if queries[q] in seen_texts:
            continue
        selected.append(q)
        seen_texts.add(queries[q])
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError("Insufficient disjoint queries")
    positives = set().union(*(labels[q] for q in selected))
    distractors = ordered(set(corpus) - positives - dev_candidates, "researchlinks-lean-holdout-pool-v2")[:8192]
    candidates = ordered(positives | set(distractors), "researchlinks-lean-holdout-order-v2")
    return {"source_hashes": HASHES, "development_plan_hash": digest_file(development_path),
            "encoder_revision": REVISION, "encoder_files": model_files(MODEL),
            "protocol": "128 SHA256-first distinct labeled queries, excluding development query IDs, exact query text and any labeled premise in the development pool. Shared candidate pool includes all their labeled premises and 8192 hash-selected remaining declarations, excluding all development candidate IDs. BGE normalized cosine with standard query prefix; case-sensitive character 3-5 gram TF-IDF; equal-weight reciprocal rank fusion constant 60. Primary MRR; secondary Hit@1/10/50 and macro Recall@10/50. No tuning or exclusions after scoring. Paired query bootstrap 20000 draws and two-sided random sign flips 200000 draws, seed 20261222; nominal intervals and p-values for TF-IDF and fusion versus BGE. Public labels are positive-only and queries may be dependent. Constructed pool, not full-library recall.",
            "query_ids": selected, "candidate_ids": candidates}


def encode_cached(model, texts, name):
    cache = OUT / "vectors" / name
    cache.mkdir(parents=True, exist_ok=True)
    arrays = []
    for start in range(0, len(texts), 256):
        chunk = texts[start:start+256]
        identity = hashlib.sha256(json.dumps([REVISION, chunk], ensure_ascii=False).encode()).hexdigest()
        path = cache / f"{start:05d}-{identity}.npy"
        if path.exists():
            values = np.load(path, allow_pickle=False)
        else:
            values = model.encode(chunk, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}-",suffix=".tmp",dir=cache)
            try:
                with os.fdopen(fd,"wb") as f:
                    np.save(f, values, allow_pickle=False)
                    f.flush();os.fsync(f.fileno())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):os.unlink(temporary)
        if (values.shape != (len(chunk), 1024) or not np.isfinite(values).all()
                or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4)):
            raise ValueError("Invalid embedding checkpoint")
        arrays.append(values)
        print(f"{name}: {min(start+len(chunk),len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(arrays)


def paired(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(20261222)
    samples = rng.integers(len(delta), size=(20000, len(delta)))
    ci = np.percentile(delta[samples].mean(axis=1), (2.5, 97.5)).tolist()
    exceedances = 0
    for _ in range(20):
        signs = rng.choice((-1, 1), size=(10000, len(delta)))
        exceedances += int(np.sum(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-10))
    return {"delta": float(delta.mean()), "ci95": ci, "p": (exceedances+1)/200001}


def evaluate(plan, corpus, queries, labels):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer

    ids, qids = plan["candidate_ids"], plan["query_ids"]
    texts = [corpus[i] for i in ids]
    question_texts = [queries[q] for q in qids]
    model = SentenceTransformer(str(MODEL), device="mps", local_files_only=True)
    docs = encode_cached(model, texts, "docs")
    query = encode_cached(model, [PREFIX + t for t in question_texts], "queries")
    truncated = {"docs": sum(len(model.tokenizer.encode(t, truncation=False, verbose=False)) > model.max_seq_length for t in texts),
                 "queries": sum(len(model.tokenizer.encode(PREFIX+t, truncation=False, verbose=False)) > model.max_seq_length for t in question_texts)}
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False)
    lex_docs = vectorizer.fit_transform(texts)
    dense = query @ docs.T
    lexical = (vectorizer.transform(question_texts) @ lex_docs.T).toarray()
    rows = []
    for i, qid in enumerate(qids):
        row = {"query_id": qid}
        fused = np.zeros(len(ids))
        for method, values in (("bge", dense[i]), ("tfidf", lexical[i])):
            order = sorted(range(len(ids)), key=lambda j: (-float(values[j]), ids[j]))
            row[method] = metrics([ids[j] for j in order], labels[qid])
            fused[order] += 1 / (60 + np.arange(1, len(ids)+1))
        order = sorted(range(len(ids)), key=lambda j: (-float(fused[j]), ids[j]))
        row["fusion"] = metrics([ids[j] for j in order], labels[qid])
        rows.append(row)
    methods = ("bge", "tfidf", "fusion")
    summary = {method: {metric: float(np.mean([r[method][metric] for r in rows]))
                        for metric in rows[0][method]} for method in methods}
    comparisons = {method: paired([r[method]["mrr"] for r in rows], [r["bge"]["mrr"] for r in rows])
                   for method in methods[1:]}
    return {"plan_hash": digest_file(PLAN), "query_count": len(qids), "candidate_count": len(ids),
            "truncated_inputs": truncated, "summary": summary, "comparisons": comparisons, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "score"))
    args = parser.parse_args()
    corpus, queries, labels = read_sources()
    plan = make_plan(corpus, queries, labels)
    OUT.mkdir(exist_ok=True)
    if args.command == "freeze":
        with PLAN.open("x") as f:
            json.dump(plan, f, indent=2)
        print(f"Frozen {len(plan['query_ids'])} questions, {len(plan['candidate_ids'])} candidates")
    else:
        if json.loads(PLAN.read_text()) != plan or RESULT.exists():
            raise ValueError("Frozen plan changed or results already exist")
        result = evaluate(plan, corpus, queries, labels)
        with RESULT.open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps({k:v for k,v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
