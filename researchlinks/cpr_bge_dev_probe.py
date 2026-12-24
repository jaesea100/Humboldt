"""Offline, train-only CPR proxy; run only after the full index build exits."""
import argparse
import os, hashlib, json
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch, transformers, sentence_transformers
from sentence_transformers import SentenceTransformer
from build_index import MODEL, REVISION, model_files
from representation import evidence_pass
parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("mps","cpu"), default="mps")
device = parser.parse_args().device
root = Path("data/CPR")
prior = json.loads((root / "tfidf_subset_dev_results.json").read_text())
with np.load("data/humboldt_abstract_index.npz", allow_pickle=False) as archive:
    meta = json.loads(archive["metadata"].item())
if meta.get("limited") or meta.get("model") != "BAAI/bge-large-en-v1.5" or meta.get("revision") != REVISION or meta.get("model_files_sha256") != model_files(MODEL):
    raise ValueError("Full index or cached model provenance mismatch")
versions = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
if any(meta.get(k) != v for k, v in versions.items()) or (device == "mps" and not torch.backends.mps.is_available()):
    raise ValueError("Library or MPS mismatch; no fallback")
rows = [json.loads(line) for line in (root / "train.jsonl").open()]
docs = {}
for line in (root / "papers.jsonl").open():
    p = json.loads(line)
    if isinstance(p.get("abstract"), str) and p["abstract"].strip():
        docs[p["corpusid"]] = p["abstract"].strip()
eligible = []
for r in rows:
    q, pos = r["q_corpusid"], r["positive"]["corpusid"]
    neg = [n["corpusid"] for n in r["negatives"] if n["corpusid"] in docs]
    if q in docs and pos in docs and len(neg) >= 3 and len(set([q, pos] + neg)) == len(neg) + 2:
        eligible.append((r["query_id"], q, pos, neg))
eligible.sort(key=lambda x: hashlib.sha256(x[0].encode()).hexdigest())
dev, reserved = eligible[:len(eligible)//2], eligible[len(eligible)//2:]
if [r[0] for r in dev] != prior["dev_ids"] or [r[0] for r in reserved] != prior["reserved_ids"]:
    raise ValueError("Subset drift")
ids = sorted({i for _, q, pos, neg in dev for i in [q, pos] + neg})
ix = {pid: i for i, pid in enumerate(ids)}
cues = {pid: " ".join(e["text"] for e in evidence_pass(docs[pid])["evidence"]) for pid in ids}
views = {"full": [docs[i] for i in ids], "cue": [cues[i] or docs[i] for i in ids]}
model = SentenceTransformer(str(MODEL), device=device, local_files_only=True)
if model.max_seq_length != meta["max_seq_length"]:
    raise ValueError("Token limit mismatch")
results, truncated = {}, {}
for name, texts in views.items():
    truncated[name] = [pid for pid, t in zip(ids, texts) if len(model.tokenizer.encode(t, add_special_tokens=True, truncation=False, verbose=False)) > model.max_seq_length]
    vectors = np.asarray(model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    if vectors.shape != (len(ids), 1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid vectors")
    per = []
    for query_id, q, pos, neg in dev:
        scores = vectors[ix[q]] @ vectors[[ix[i] for i in [pos] + neg]].T
        p, ns = float(scores[0]), [float(x) for x in scores[1:]]
        greater = sum(n > p + 1e-7 for n in ns)
        equal = 1 + sum(abs(n - p) <= 1e-7 for n in ns)
        pair = sum(1 if p > n + 1e-7 else 0.5 if abs(p - n) <= 1e-7 else 0 for n in ns) / len(ns)
        rr = sum(1 / (greater + k) for k in range(1, equal + 1)) / equal
        per.append({"query_id": query_id, "negatives": len(neg), "pairwise": pair, "rr": rr, "top1": 1/equal if greater == 0 else 0})
    results[name] = {"mean_pairwise": sum(r["pairwise"] for r in per)/len(per), "mean_rr": sum(r["rr"] for r in per)/len(per), "mean_top1": sum(r["top1"] for r in per)/len(per), "per_query": per}
def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()
out = {"device": device, "scope": "Same 26 CPR train dev source abstracts and reduced supplied pools as TF-IDF diagnostic; cached BGE cosine", "limitations": prior["limitations"].replace("Not site BGE", "Not the site ranking path") + " BGE here is not the Humboldt site corpus or a held-out result.", "dev_ids": prior["dev_ids"], "reserved_ids": prior["reserved_ids"], "documents": len(ids), "cue_fallbacks": sum(not cues[i] for i in ids), "truncated_ids": truncated, "source_sha256": {p.name: file_hash(p) for p in (root / "train.jsonl", root / "papers.jsonl")}, "model_revision": REVISION, "model_files_sha256": meta["model_files_sha256"], "versions": versions, "results": results}
(root / "bge_subset_dev_results.json").write_text(json.dumps(out, indent=2) + "\n")
print({k: {m: v[m] for m in ("mean_pairwise", "mean_rr", "mean_top1")} for k, v in results.items()})
print("truncated", {k: len(v) for k, v in truncated.items()})
