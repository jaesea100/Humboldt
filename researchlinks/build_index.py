"""Offline rebuild of a traceable abstract index; never edits the source corpus."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import sentence_transformers
import transformers
from sentence_transformers import SentenceTransformer

REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
MODEL = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots" / REVISION
CORPUS = Path.home() / "Developer/Mercury/raw/humboldt_corpus.jsonl"

def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def model_files(path):
    if not path.is_dir():
        raise FileNotFoundError(f"Cached model snapshot missing: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Empty model snapshot")
    return {str(p.relative_to(path)): digest_file(p) for p in files}

def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids, texts = [], []
    seen = set()
    for row in rows:
        pid, abstract = row.get("id"), row.get("abstract")
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError(f"Missing or duplicate id: {pid!r}")
        if not isinstance(abstract, str) or not abstract.strip():
            raise ValueError(f"Missing abstract: {pid}")
        seen.add(pid)
        ids.append(pid)
        texts.append(abstract.strip())
    if not ids:
        raise ValueError("Empty corpus")
    return ids, texts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test only")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; no silent encoder fallback")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    source_hash = digest_file(CORPUS)
    ids, texts = load_rows(CORPUS)
    if args.limit:
        ids, texts = ids[:args.limit], texts[:args.limit]
    hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    files = model_files(MODEL)
    model = SentenceTransformer(str(MODEL), device="mps", local_files_only=True)
    vectors = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(ids), 1024) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding shape or values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Vectors not normalized")
    if digest_file(CORPUS) != source_hash or model_files(MODEL) != files:
        raise RuntimeError("Source or model changed during build")
    meta = {"format": 1, "model": "BAAI/bge-large-en-v1.5", "revision": REVISION, "model_files_sha256": files, "source_sha256": source_hash, "text": "abstract.strip()", "count": len(ids), "dimension": 1024, "normalized": True, "max_seq_length": model.max_seq_length, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__, "torch": torch.__version__, "device": "mps", "limited": bool(args.limit)}
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, ids=np.asarray(ids), abstract=vectors, text_sha256=np.asarray(hashes), metadata=json.dumps(meta, sort_keys=True))
    os.replace(temp, out)
    print(f"Wrote {out}: {len(ids)} vectors, source {source_hash}", flush=True)

if __name__ == "__main__":
    main()
