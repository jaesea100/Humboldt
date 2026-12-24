"""Offline query encoder; refuses to mix incompatible index and model."""
import os
from pathlib import Path
from threading import Lock
import numpy as np
from fresh_index import model_files

REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
MODEL = Path(os.environ.get("RESEARCHLINKS_BGE_MODEL_PATH", str(Path.home() / ".cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots" / REVISION)))
RETRIEVAL_PREFIX = "Represent this sentence for searching relevant passages: "

class QueryTooLong(ValueError):
    pass


class QueryEncoder:
    def __init__(self, metadata, *, device="mps"):
        if device not in ("mps", "cpu"):
            raise ValueError("Expected mps or cpu")
        self.device = device
        self.metadata = metadata
        self.lock = Lock()
        self.model = None

    def _load(self):
        meta = self.metadata
        if meta.get("model") != "BAAI/bge-large-en-v1.5" or meta.get("revision") != REVISION:
            raise ValueError("Index encoder revision unsupported")
        if model_files(MODEL) != meta.get("model_files_sha256"):
            raise ValueError("Cached encoder files differ from index")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        import sentence_transformers
        import transformers
        from sentence_transformers import SentenceTransformer
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; no silent fallback")
        versions = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
        if any(meta.get(k) != v for k, v in versions.items()):
            raise ValueError("Encoder library versions differ from index")
        model = SentenceTransformer(str(MODEL), device=self.device, local_files_only=True)
        if model.max_seq_length != meta.get("max_seq_length"):
            raise ValueError("Encoder token limit differs from index")
        self.model = model

    def encode(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Abstract required")
        with self.lock:
            if self.model is None:
                self._load()
            token_count = len(self.model.tokenizer.encode(text.strip(), add_special_tokens=True, truncation=False, verbose=False))
            if token_count > self.metadata["max_seq_length"]:
                raise QueryTooLong(f"Abstract has {token_count} tokens; limit is {self.metadata['max_seq_length']}. Shorten it and try again.")
            vector = np.asarray(self.model.encode(text.strip(), normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
            if vector.shape != (1024,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
                raise ValueError("Invalid query embedding")
            return vector
