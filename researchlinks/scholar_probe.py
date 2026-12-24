"""Exploratory author-labelled, closed-pool ranking probe. Not full retrieval."""
import hashlib, json, math, os
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from representation import evidence_pass
os.environ["HF_HUB_OFFLINE"] = "1"
torch.set_num_threads(4)
root = Path(__file__).resolve().parent
data = root / "data" / "ScholarCatalyst"
def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]
queries = {r["id"]: r for r in rows(data / "queries.jsonl")}
rels = rows(data / "core_query.jsonl")
ordered = sorted(rels, key=lambda r: hashlib.sha256(r["query_id"].encode()).hexdigest())
dev = ordered[:32]
manifest = {"method": "SHA256(query_id) ascending", "dev_ids": [r["query_id"] for r in dev], "reserved_count": len(ordered)-len(dev)}
(data / "probe_manifest.json").write_text(json.dumps(manifest, indent=2))
needed = set()
for r in dev:
    needed.update(x["id"] for x in r["positive_docs"])
    needed.update(r["hard_negatives"])
docs = {}
with (data / "corpus.jsonl").open() as f:
    for line in f:
        r = json.loads(line)
        if r["id"] in needed:
            docs[r["id"]] = r
missing = needed - docs.keys()
if missing:
    raise RuntimeError(f"Missing {len(missing)} candidate documents; do not silently drop")
print("development queries", len(dev), "unique candidates", len(docs), "reserved", len(ordered)-len(dev), flush=True)
ids = sorted(docs)
full = [(docs[i].get("title") or "") + "\n" + (docs[i].get("text") or "") for i in ids]
cue = []
fallback = 0
for i, raw in zip(ids, full):
    spans = evidence_pass(docs[i].get("text") or "")["evidence"]
    if not spans:
        cue.append(raw)
        fallback += 1
    else:
        cue.append((docs[i].get("title") or "") + "\n" + " ".join(s["text"] for s in spans))
qtext = [queries[r["query_id"]]["question"] for r in dev]
prefix = "Represent this sentence for searching relevant passages: "
model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu", local_files_only=True)
qv = model.encode([prefix + q for q in qtext], batch_size=8, normalize_embeddings=True, show_progress_bar=True)
fv = model.encode(full, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
cv = model.encode(cue, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
if qv.shape[1] != fv.shape[1] or not np.isfinite(fv).all() or not np.isfinite(cv).all():
    raise RuntimeError("Invalid embeddings")
del model
cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu", max_length=256, local_files_only=True)
idx = {pid: i for i, pid in enumerate(ids)}
def metrics(pos, neg, scores):
    ranks = sorted(pos + neg, key=lambda p: (-scores[p], p))
    rr = 1 / (next(j for j, p in enumerate(ranks, 1) if p in pos))
    gain = sum((1 / math.log2(j+1)) for j, p in enumerate(ranks[:5], 1) if p in pos)
    ideal = sum(1 / math.log2(j+1) for j in range(1, min(5, len(pos))+1))
    wins = sum((scores[p] > scores[n]) + 0.5*(scores[p] == scores[n]) for p in pos for n in neg) / (len(pos)*len(neg))
    return {"rr": rr, "ndcg5": gain/ideal, "pairwise": wins}
output = []
for n, r in enumerate(dev):
    pos = sorted(set(x["id"] for x in r["positive_docs"]))
    neg = sorted(set(r["hard_negatives"]))
    if not pos or not neg or set(pos) & set(neg):
        raise RuntimeError("Invalid candidate labels for " + r["query_id"])
    pool = pos + neg
    raw_s = {p: float(qv[n] @ fv[idx[p]]) for p in pool}
    cue_s = {p: float(qv[n] @ cv[idx[p]]) for p in pool}
    ce = cross.predict([(qtext[n], full[idx[p]]) for p in pool], batch_size=16, show_progress_bar=False)
    ce_s = {p: float(s) for p, s in zip(pool, ce)}
    output.append({"query_id": r["query_id"], "positive_count": len(pos), "negative_count": len(neg), "raw": metrics(pos, neg, raw_s), "cue": metrics(pos, neg, cue_s), "cross": metrics(pos, neg, ce_s)})
    print(n+1, r["query_id"], output[-1]["raw"], output[-1]["cross"], flush=True)
result = {"warning": "Closed labelled pool only; not corpus recall or a mechanism benchmark. Exploratory 32-query development subset.", "fallback_count": fallback, "unique_candidates": len(ids), "rows": output}
for method in ("raw", "cue", "cross"):
    result[method + "_mean"] = {k: float(np.mean([r[method][k] for r in output])) for k in ("rr", "ndcg5", "pairwise")}
(data / "closed_pool_dev_results.json").write_text(json.dumps(result, indent=2))
print("SUMMARY", {k: result[k] for k in ("raw_mean", "cue_mean", "cross_mean")}, "cue fallback", fallback, flush=True)
