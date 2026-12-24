import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from app_v2 import create_app
from token_limits import TokenCounter

class PaperLimitsTests(unittest.TestCase):
    def test_counter_checks_hash_and_counts_untruncated(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "tokenizer.json").write_bytes(b"fixture")
            digest = hashlib.sha256(b"fixture").hexdigest()
            meta = {"model_files_sha256": {"tokenizer.json": digest}}
            class Fake:
                def no_truncation(self):
                    self.untruncated = True
                def encode(self, text, add_special_tokens):
                    assert text == "sample" and add_special_tokens
                    return SimpleNamespace(ids=[1, 2, 3])
            fake = Fake()
            with patch("token_limits.Tokenizer.from_file", return_value=fake):
                counter = TokenCounter(d, meta)
                self.assertTrue(fake.untruncated)
                self.assertEqual(counter(" sample "), 3)
            with self.assertRaises(ValueError):
                TokenCounter(d, {"model_files_sha256": {"tokenizer.json": "wrong"}})

    def test_flags_in_api(self):
        corpus = {"a": {"title": "A", "abstract": "x" * 1500}}
        app = create_app(["a"], np.array([[1, 0]], dtype=np.float32), {"model": "test", "max_seq_length": 512}, corpus, {"a": "X"}, None, token_counter=lambda _: 513)
        paper = TestClient(app).get("/api/paper/a").json()
        self.assertTrue(paper["snapshot_may_be_truncated"])
        self.assertTrue(paper["vector_truncated"])
        self.assertEqual(paper["token_limit"], 512)

if __name__ == "__main__":
    unittest.main()
