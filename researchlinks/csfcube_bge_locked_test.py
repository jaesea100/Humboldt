"""Frozen full-abstract baseline vs cue comparator on CSFCube method fold1-test. Not cross-field proof."""
import os, json, math, hashlib
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch, transformers, sentence_transformers
from sentence_transformers import SentenceTransformer
from build_index import MODEL, REVISION, model_files
from representation import evidence_pass
root = Path("data/CSFCube")
outpath = root / "bge_fold1_test_locked.json"
if outpath.exists(): raise FileExistsError(outpath)
with np.load("data/humboldt_abstract_index.npz", allow_pickle=False) as a: meta = json.loads(a["metadata"].item())
versions = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
if meta.get("limited") or meta.get("model") != "BAAI/bge-large-en-v1.5" or meta.get("revision") != REVISION or meta.get("model_files_sha256") != model_files(MODEL): raise ValueError("Index/model provenance mismatch")
if any(meta.get(k) != v for k, v in versions.items()) or not torch.backends.mps.is_available(): raise ValueError("Library or MPS mismatch")
splits_path = root / "evaluation_splits.json"
ann_path = root / "test-pid2anns-csfcube-method.json"
docs_path = root / "abstracts-csfcube-preds.jsonl"
splits = json.loads(splits_path.read_text())["method"]
dev = [x.rsplit("_", 1)[0] for x in splits["fold1_dev"]]
test = [x.rsplit("_", 1)[0] for x in splits["fold1_test"]]
assert len(dev) == 8 and len(test) == 9 and not set(dev) & set(test)
anns = json.loads(ann_path.read_text())
docs = {d["paper_id"]: d for d in map(json.loads, docs_path.read_text().splitlines())}
ids = sorted(set(test) | {p for q in test for p in anns[q]["cands"]})
assert all(p in docs for p in ids)
full, cue, fallback = [], [], 0
for p in ids:
    abstract = " ".join(docs[p]["abstract"])
    full.append(abstract)
    spans = evidence_pass(abstract)["evidence"]
    c = " ".join(x["text"] for x in spans)
    if not c: fallback += 1
    cue.append(c or abstract)
model = SentenceTransformer(str(MODEL), device="mps", local_files_only=True)
if model.max_seq_length != meta["max_seq_length"]: raise ValueError("Token limit mismatch")
vectors, truncated = {}, {}
for name, texts in [("full", full), ("cue", cue)]:
    truncated[name] = [p for p, t in zip(ids, texts) if len(model.tokenizer.encode(t, add_special_tokens=True, truncation=False, verbose=False)) > model.max_seq_length]
    vectors[name] = np.asarray(model.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    assert vectors[name].shape == (len(ids), 1024) and np.isfinite(vectors[name]).all() and np.allclose(np.linalg.norm(vectors[name], axis=1), 1, atol=1e-4)
ix = {p: i for i, p in enumerate(ids)}
def metrics(grades, scores, cands):
    order = sorted(range(len(cands)), key=lambda i: (-float(scores[i]), cands[i]))
    dcg = lambda gs: sum((2 ** g - 1) / math.log2(i+2) for i, g in enumerate(gs[:20]))
    den = dcg(sorted(grades, reverse=True))
    return {"ndcg20": dcg([grades[i] for i in order]) / den if den else None, "p10_ge2": sum(grades[i] >= 2 for i in order[:10]) / 10}
rows = []
for q in test:
    cands, grades = anns[q]["cands"], anns[q]["relevance_adju"]
    assert len(cands) == len(grades) and all(g in (0, 1, 2, 3) for g in grades)
    row = {"query": q, "pool_size": len(cands), "positive_ge2": sum(g >= 2 for g in grades)}
    for name, v in vectors.items(): row[name] = metrics(grades, v[ix[q]] @ v[[ix[p] for p in cands]].T, cands)
    rows.append(row)
summary = {name: {m: float(np.mean([r[name][m] for r in rows if r[name][m] is not None])) for m in ("ndcg20", "p10_ge2")} for name in vectors}
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (splits_path, ann_path, docs_path)}
result = {"scope": "Frozen full abstract and cue comparator; 9 method test queries, expert-adjudicated supplied pools. Not cross-field analogy validation or corpus recall.", "primary": "full nDCG@20", "query_ids": test, "unique_docs": len(ids), "cue_fallbacks": fallback, "truncated_ids": truncated, "input_sha256": hashes, "model_revision": REVISION, "model_files_sha256": meta["model_files_sha256"], "versions": versions, "summary": summary, "rows": rows}
outpath.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(summary, indent=2))
