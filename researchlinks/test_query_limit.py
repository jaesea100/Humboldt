import unittest
import numpy as np
from fastapi.testclient import TestClient
from app_v2 import create_app
from embed_query import QueryEncoder, QueryTooLong

class Tokenizer:
    def __init__(self, count):
        self.count = count
    def encode(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": True, "truncation": False, "verbose": False}
        return [0] * self.count

class Model:
    def __init__(self, count):
        self.tokenizer = Tokenizer(count)
        self.calls = 0
    def encode(self, text, **kwargs):
        self.calls += 1
        return np.ones(1024, dtype=np.float32) / 32

class LimitTests(unittest.TestCase):
    def test_boundary_and_rejection_before_encoding(self):
        encoder = QueryEncoder({"max_seq_length": 512})
        encoder.model = Model(512)
        self.assertEqual(encoder.encode("sample abstract").shape, (1024,))
        encoder.model.tokenizer.count = 513
        with self.assertRaisesRegex(QueryTooLong, "513 tokens"):
            encoder.encode("sample abstract")
        self.assertEqual(encoder.model.calls, 1)

    def test_api_reports_user_input_error(self):
        class TooLong:
            def encode(self, text):
                raise QueryTooLong("limit exceeded")
        corpus = {"a": {"title": "A", "abstract": "An abstract with enough characters to test."}}
        app = create_app(["a"], np.array([[1, 0]], dtype=np.float32), {"model": "test", "max_seq_length": 512}, corpus, {"a": "X"}, TooLong())
        response = TestClient(app).post("/api/abstract", json={"abstract": corpus["a"]["abstract"]})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "limit exceeded")

if __name__ == "__main__":
    unittest.main()
