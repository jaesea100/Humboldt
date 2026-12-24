import unittest
import numpy as np
from rank_abstracts import rank

class RankTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["source", "z", "a", "missing"]
        self.vectors = np.array([[1, 0], [.8, .6], [.8, .6], [.6, .8]], dtype=np.float32)
        self.fields = {"source": "X", "a": "Y", "z": "X"}
    def test_all_excludes_source_and_breaks_ties(self):
        got = rank(self.ids, self.vectors, [1, 0], self.fields, exclude=["source"])
        self.assertEqual([x[0] for x in got], ["a", "z", "missing"])
    def test_cross_excludes_unknown_and_same_field(self):
        got = rank(self.ids, self.vectors, [1, 0], self.fields, scope="cross", source_field="X")
        self.assertEqual([x[0] for x in got], ["a"])
    def test_duplicate_ties_backfill_before_cutoff(self):
        groups = dict(source=1, z=2, a=2, missing=3)
        got = rank(self.ids, self.vectors, [1, 0], self.fields, exclude=["source"],
                   limit=2, group_by_id=groups)
        self.assertEqual([pid for pid, _ in got], ["a", "missing"])

    def test_invalid_query_or_scope(self):
        with self.assertRaises(ValueError): rank(self.ids, self.vectors, [0, 0], self.fields)
        with self.assertRaises(ValueError): rank(self.ids, self.vectors, [1, 0], self.fields, scope="cross")
        with self.assertRaises(ValueError): rank(self.ids, self.vectors, [1], self.fields)

if __name__ == "__main__": unittest.main()
