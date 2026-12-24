"""Offline synthetic-twin probe. Candidate generation and injected-target accounting are explicit."""
import json, os, time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
os.environ["HF_HUB_OFFLINE"] = "1"
torch.set_num_threads(4)
home = Path.home() / "Developer"
raw = home / "Mercury/raw"
pairs = [p for p in json.loads((home / "puzzle/experiments/collapse_pairs.json").read_text())["pairs"] if p.get("label", "").startswith("GOOD")]
z = np.load(raw / "humboldt_live_vectors.npz")
ids = z["ids"].tolist()
pool = z["abstract"].astype(np.float32)
pool /= np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-12)
texts = json.loads((raw / "humboldt_pool_texts.json").read_text())
missing = sum(not texts.get(str(i)) for i in ids)
print("pairs", len(pairs), "pool", len(ids), "missing text", missing, flush=True)
emb = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu", local_files_only=True)
queries = [p["a"]["text"] for p in pairs]
targets = [p["b"]["text"] for p in pairs]
vecs = emb.encode(queries + targets, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
del emb
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu", max_length=256, local_files_only=True)
outcomes = []
for n, p in enumerate(pairs):
    sims = pool @ vecs[n]
    target_sim = float(vecs[n] @ vecs[len(pairs) + n])
    base_rank = int((sims > target_sim).sum()) + 1
    order = np.argsort(-sims)[:999 if base_rank <= 1000 else 1000]
    candidates = [texts.get(str(ids[j]), "") for j in order]
    scores = ce.predict([(queries[n], t or "") for t in candidates] + [(queries[n], targets[n])], batch_size=32, show_progress_bar=False)
    oracle_rank = int((scores[:-1] > scores[-1]).sum()) + 1
    actual_rank = oracle_rank if base_rank <= 1000 else None
    outcomes.append((base_rank, actual_rank, oracle_rank))
    print(p["id"], "base", base_rank, "rerank", actual_rank, "oracle", oracle_rank, flush=True)
print("coverage@1000", sum(b <= 1000 for b, _, _ in outcomes), "/", len(outcomes))
print("baseline@100", sum(b <= 100 for b, _, _ in outcomes), "rerank@100", sum(r is not None and r <= 100 for _, r, _ in outcomes))
print("Oracle ranks include targets outside candidate pool; they are NOT actual retrieval.", flush=True)
