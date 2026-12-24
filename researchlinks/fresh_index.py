"""Read and verify a rebuilt index against its source and encoder."""
import hashlib
import json
from pathlib import Path
import numpy as np

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def model_files(path):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError("Encoder snapshot missing")
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Encoder snapshot empty")
    return {str(p.relative_to(path)): digest_file(p) for p in files}

def load_index(index_path, corpus_path, allow_limited=False):
    with np.load(index_path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"].tolist()]
        vectors = np.asarray(z["abstract"], dtype=np.float32)
        hashes = [str(x) for x in z["text_sha256"].tolist()]
        meta = json.loads(str(z["metadata"].item()))
    if meta.get("format") != 1 or meta.get("model") != "BAAI/bge-large-en-v1.5" or meta.get("text") != "abstract.strip()":
        raise ValueError("Unsupported index format or encoder")
    if meta.get("limited") and not allow_limited:
        raise ValueError("Smoke-test index cannot serve the site")
    if digest_file(corpus_path) != meta.get("source_sha256"):
        raise ValueError("Corpus changed since index build")
    rows = [json.loads(line) for line in Path(corpus_path).read_text(encoding="utf-8").splitlines()]
    if allow_limited and meta.get("limited"):
        rows = rows[:len(ids)]
    expected_ids = [r.get("id") for r in rows]
    expected_hashes = [hashlib.sha256(r["abstract"].strip().encode("utf-8")).hexdigest() for r in rows]
    if not ids or len(set(ids)) != len(ids) or ids != expected_ids or hashes != expected_hashes:
        raise ValueError("ID order or text hashes do not match corpus")
    if meta.get("count") != len(ids) or meta.get("dimension") != 1024 or not meta.get("normalized"):
        raise ValueError("Invalid index metadata")
    if vectors.shape != (len(ids), 1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid index vectors")
    return ids, vectors, meta
