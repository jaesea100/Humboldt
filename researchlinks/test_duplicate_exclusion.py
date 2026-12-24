import unittest
import numpy as np
from fastapi.testclient import TestClient
from app_v2 import create_app

class DuplicateExclusionTest(unittest.TestCase):
    def test_paper_query_excludes_only_identical_source_text(self):
        ids = ["a", "b", "c"]
        same = "An identical abstract describes a tested process."
        corpus = {"a": {"title": "A", "abstract": same}, "b": {"title": "B", "abstract": same}, "c": {"title": "C", "abstract": "A related but different abstract describes a process."}}
        fields = {"a": "Y", "b": "X", "c": "X"}
        app = create_app(ids, np.array([[1, 0], [1, 0], [.8, .6]], dtype=np.float32), {"model": "test", "max_seq_length": 512}, corpus, fields, None)
        client = TestClient(app)
        data = client.get("/api/connections/a", params={"scope": "cross"}).json()
        self.assertEqual(data["excluded_exact"], 1)
        self.assertEqual([row["id"] for row in data["results"]], ["c"])
        self.assertEqual(client.get("/api/paper/b").status_code, 200)
        for scope, expected in [("all", "a"), ("cross", "a")]:
            rows = client.get("/api/connections/c", params={"scope": scope}).json()["results"]
            self.assertEqual([row["id"] for row in rows], [expected])

if __name__ == "__main__":
    unittest.main()
