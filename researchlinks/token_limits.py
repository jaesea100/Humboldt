"""Count input tokens with the exact tokenizer recorded in the index."""
import hashlib
from pathlib import Path
from tokenizers import Tokenizer

class TokenCounter:
    def __init__(self, model_path, metadata):
        path = Path(model_path) / "tokenizer.json"
        expected = metadata.get("model_files_sha256", {}).get("tokenizer.json")
        if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Tokenizer differs from indexed model")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()

    def __call__(self, text):
        return len(self.tokenizer.encode(text.strip(), add_special_tokens=True).ids)
