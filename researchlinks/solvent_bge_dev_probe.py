"""BGE closed-pool SOLVENT dev diagnostic. Run only after the full index build."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch
import transformers
import sentence_transformers
from sentence_transformers import SentenceTransformer
from build_index import MODEL, REVISION, model_files

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
device = parser.parse_args().device
root = Path("data/SOLVENT")
abstract_file = root / "cscw50_papers-abstracts.csv"
pair_file = root / "gold_analogy_pairs_with-explanations.csv"
prior = json.loads((root / "tfidf_dev_results.json").read_text())
with np.load("data/humboldt_abstract_index.npz", allow_pickle=False) as archive:
    meta = json.loads(archive["metadata"].item())
if meta.get("limited") or meta.get("model") != "BAAI/bge-large-en-v1.5" or meta.get("revision") != REVISION or meta.get("model_files_sha256") != model_files(MODEL):
    raise ValueError("full index or cached model provenance mismatch")
versions = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
if any(meta.get(k) != v for k, v in versions.items()) or (device == "mps" and not torch.backends.mps.is_available()):
    raise ValueError("library or MPS mismatch; no fallback")
def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
a = read_rows(abstract_file)
docs = {r["paperID"]: r["abstract"].strip() for r in a}
ids = sorted(docs)
if len(a) != 50 or len(ids) != 50 or not all(docs.values()) or set(ids) != set(prior["dev_query_ids"] + prior["reserved_query_ids"]):
    raise ValueError("corpus IDs or abstracts invalid")
relevant = {pid: set() for pid in ids}
seen = set()
for row in read_rows(pair_file):
    x, y = row["doc1"], row["doc2"]
    pair = tuple(sorted((x, y)))
    if x not in docs or y not in docs or x == y or pair in seen:
        raise ValueError("invalid pair")
    seen.add(pair)
    relevant[x].add(y)
    relevant[y].add(x)
if len(seen) != 259:
    raise ValueError("unexpected pair count")
model = SentenceTransformer(str(MODEL), device=device, local_files_only=True)
if model.max_seq_length != meta["max_seq_length"]:
    raise ValueError("token limit differs")
over = [pid for pid in ids if len(model.tokenizer.encode(docs[pid], add_special_tokens=True, truncation=False, verbose=False)) > model.max_seq_length]
vectors = np.asarray(model.encode([docs[pid] for pid in ids], batch_size=8, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
if vectors.shape != (50, 1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
    raise ValueError("invalid vectors")
sim = vectors @ vectors.T
positions = {pid: i for i, pid in enumerate(ids)}
per = []
for qid in prior["dev_query_ids"]:
    targets = relevant[qid]
    if not targets:
        continue
    i = positions[qid]
    rank = sorted((p for p in ids if p != qid), key=lambda p: (-float(sim[i, positions[p]]), p))
    hits = sum(p in targets for p in rank[:10])
    per.append({"query": qid, "known_count": len(targets), "known_hits_at_10": hits, "known_recall_at_10": hits / len(targets), "top10": rank[:10]})
if not per:
    raise ValueError("no evaluable queries")
result = {"device": device, "scope": "BGE full abstract, same 25 dev queries and 50-paper closed pool as TF-IDF diagnostic", "limitations": "Curated partly model-assisted positives; other pairs unlabeled. Same-field, no cross-field proof, no corpus-wide recall. Same cached model, but candidates are not the Humboldt corpus and this is not its ranking path.", "revision": REVISION, "model_files_sha256": meta["model_files_sha256"], "versions": versions, "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (abstract_file, pair_file)}, "max_seq_length": model.max_seq_length, "truncated_ids": over, "evaluable_queries": len(per), "mean_known_hits_at_10": sum(x["known_hits_at_10"] for x in per)/len(per), "mean_known_recall_at_10": sum(x["known_recall_at_10"] for x in per)/len(per), "per_query": per}
out = root / "bge_dev_results.json"
assert result["source_sha256"] == prior["file_sha256"]
out.write_text(json.dumps(result, indent=2) + "\n")
print("evaluable", len(per), "known hits@10", result["mean_known_hits_at_10"], "known recall@10", result["mean_known_recall_at_10"], "truncated", len(over), "wrote", out)
