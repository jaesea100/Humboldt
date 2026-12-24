import hashlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
from fresh_index import load_index, digest_file

class FreshIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "corpus.jsonl"
        self.rows = [{"id": "a", "abstract": "alpha"}, {"id": "b", "abstract": "beta"}]
        self.corpus.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.path = self.root / "index.npz"
        self.ids = ["a", "b"]
        self.vectors = np.eye(2, 1024, dtype=np.float32)
        self.hashes = [hashlib.sha256(r["abstract"].encode()).hexdigest() for r in self.rows]
        self.meta = {"format": 1, "model": "BAAI/bge-large-en-v1.5", "text": "abstract.strip()", "limited": False, "source_sha256": digest_file(self.corpus), "count": 2, "dimension": 1024, "normalized": True}
    def save(self):
        np.savez(self.path, ids=self.ids, abstract=self.vectors, text_sha256=self.hashes, metadata=json.dumps(self.meta))
    def test_valid(self):
        self.save()
        ids, vectors, meta = load_index(self.path, self.corpus)
        self.assertEqual(ids, self.ids)
        self.assertEqual(vectors.shape, (2, 1024))
    def test_changed_corpus_fails(self):
        self.save()
        self.corpus.write_text(self.corpus.read_text() + " ")
        with self.assertRaises(ValueError): load_index(self.path, self.corpus)
    def test_wrong_order_fails(self):
        self.ids.reverse()
        self.save()
        with self.assertRaises(ValueError): load_index(self.path, self.corpus)
    def test_bad_vectors_fail(self):
        self.vectors[0, 0] = np.nan
        self.save()
        with self.assertRaises(ValueError): load_index(self.path, self.corpus)
    def test_limited_rejected(self):
        self.meta["limited"] = True
        self.save()
        with self.assertRaises(ValueError): load_index(self.path, self.corpus)

if __name__ == "__main__": unittest.main()
