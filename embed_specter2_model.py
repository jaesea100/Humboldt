"""SPECTER2 paper embeddings (base model + proximity adapter).

Weights are cached by huggingface_hub on first run (~/.cache/huggingface/hub).
Every load after that reads straight from disk with `local_files_only=True` —
no network round-trip to check for updates.

Heavy imports (torch/transformers/adapters) are deferred into `_load()` so
merely importing this module stays instant for callers that don't need
embeddings yet (mirrors embed_p2.py's lazy `SentenceTransformer` pattern).


2026-08-23: the SPECTER2 *migration* is abandoned -- the three vector_*_specter2
columns were dropped in migration 016 with zero rows ever populated, and
server.py no longer has a PUZZLE_EMBED_MODEL switch. This file survives because
it is a pure encoder with no database coupling, and train_relevance_gate.py
still uses it to compare SPECTER2 against bge-large when training the ingest
relevance classifier.
"""

BASE_MODEL = "allenai/specter2_base"
PROXIMITY_ADAPTER = "allenai/specter2"

_tokenizer = None
_model = None


def _device_and_dtype():
    import torch

    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def _load():
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model

    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    device, dtype = _device_and_dtype()

    _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    _model = AutoAdapterModel.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    _model.load_adapter(
        PROXIMITY_ADAPTER,
        source="hf",
        load_as="proximity",
        set_active=True,
        with_head=False,
    )
    # Cast base + adapter together — casting only the base before attaching
    # the adapter leaves the two halves in different dtypes and breaks MPS matmul.
    _model.to(device=device, dtype=dtype)
    _model.eval()
    return _tokenizer, _model


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings, one 768-float row per input."""
    import torch

    if not texts:
        return []
    tokenizer, model = _load()
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512,
    ).to(model.device)
    with torch.no_grad():
        output = model(**inputs)
    vecs = output.last_hidden_state[:, 0, :]  # [CLS] token embedding
    return vecs.to(dtype=torch.float32).cpu().tolist()


if __name__ == "__main__":
    import time

    sample = "BERT: Pre-training of Deep Bidirectional Transformers[SEP]We introduce a new language representation model."
    start = time.perf_counter()
    vecs = embed([sample])
    elapsed = time.perf_counter() - start
    print(f"embedding shape: ({len(vecs)}, {len(vecs[0])})")
    print(f"load + embed time: {elapsed:.2f}s")
    assert len(vecs) == 1 and len(vecs[0]) == 768, "expected 1x768 output"
    print("OK")
