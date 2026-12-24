import unittest
from blind_review import score


class ReviewScoring(unittest.TestCase):
    key = dict(study="fixture", count=3, rows=[dict(indices=[1, 0]), dict(indices=[2, 2])])
    ratings = [["no", "yes"], ["yes", "unclear"], ["yes", "no"]]

    def test_shared_pick_and_uncertainty(self):
        report = score(self.key, dict(study="fixture", answers=self.ratings))
        self.assertEqual(report["mechanism"]["BGE"]["yes"], 2)
        self.assertEqual(report["mechanism"]["TF-IDF"]["yes"], 1)
        self.assertEqual(report["mechanism"]["BGE_only_yes"], 1)
        self.assertEqual(report["usefulness"]["either_unclear"], 1)
        self.assertEqual(report["usefulness"]["TF-IDF_only_yes"], 0)

    def test_reject_incomplete_or_foreign_export(self):
        for name, ratings in [("other", self.ratings), ("fixture", self.ratings[:2]),
                              ("fixture", [["yes", None]] * 3)]:
            with self.assertRaises(ValueError):
                score(self.key, dict(study=name, answers=ratings))
