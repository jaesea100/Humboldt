"""Audit input token lengths without loading an encoder or changing the corpus."""
import ast
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

tree = ast.parse(Path("build_index.py").read_text())
revision = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "REVISION" for t in n.targets))
model_dir = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots" / revision
tokenizer_file = model_dir / "tokenizer.json"
corpus = Path.home() / "Developer/Mercury/raw/humboldt_corpus.jsonl"
source_bytes = corpus.read_bytes()
rows = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines()]
tok = Tokenizer.from_file(str(tokenizer_file))
tok.no_truncation()
tok.no_padding()
lengths = [(r["id"], len(tok.encode(r["abstract"].strip(), add_special_tokens=True).ids)) for r in rows]
if len({pid for pid, _ in lengths}) != len(lengths):
    raise ValueError("duplicate IDs")
over = [{"id": pid, "tokens": n} for pid, n in lengths if n > 512]
report = {"source_sha256": hashlib.sha256(source_bytes).hexdigest(), "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(), "revision": revision, "special_tokens": True, "limit": 512, "count": len(lengths), "max_tokens": max(n for _, n in lengths), "over_limit": over}
output = Path("data/humboldt_token_audit.json")
output.write_text(json.dumps(report, indent=2) + "\n")
print("rows", len(lengths), "max", report["max_tokens"], "over 512", len(over), "wrote", output)
