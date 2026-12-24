"""Compare low-level token audit with the cached HF tokenizer; no encoder loaded."""
import hashlib
import json
import os
from pathlib import Path
from tokenizers import Tokenizer
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from transformers import AutoTokenizer

audit = json.loads(Path("data/humboldt_token_audit.json").read_text())
source = Path.home() / "Developer/Mercury/raw/humboldt_corpus.jsonl"
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != audit["source_sha256"]:
    raise ValueError("source changed after audit")
model = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots" / audit["revision"]
tok_file = model / "tokenizer.json"
if hashlib.sha256(tok_file.read_bytes()).hexdigest() != audit["tokenizer_sha256"]:
    raise ValueError("tokenizer changed after audit")
low = Tokenizer.from_file(str(tok_file))
low.no_truncation()
hf = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
over_ids = {r["id"] for r in audit["over_limit"]}
sample = [r for i, r in enumerate(rows) if i < 20 or r["id"] in over_ids]
mismatches = []
for row in sample:
    text = row["abstract"].strip()
    a = low.encode(text, add_special_tokens=True).ids
    b = hf.encode(text, add_special_tokens=True, truncation=False, verbose=False)
    if a != b:
        mismatches.append((row["id"], len(a), len(b)))
if mismatches:
    raise ValueError(f"tokenizer mismatch: {mismatches}")
print("HF and low-level token IDs agree for", len(sample), "samples, including", len(over_ids), "over-limit abstracts; padding:", low.padding)
