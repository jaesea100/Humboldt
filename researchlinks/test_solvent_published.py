import itertools
import unittest
from solvent_published import ROOT, measure


class PublishedProtocol(unittest.TestCase):
    def test_percentages_are_global_pair_cutoffs(self):
        ranking = list(itertools.combinations(range(50), 2))
        rows = measure(ranking, set(ranking[:12] + ranking[20:23]))
        self.assertEqual([r["pairs"] for r in rows], [12, 24, 61, 122, 183, 245, 306])
        self.assertEqual(rows[0]["precision"], 1)
        self.assertEqual(rows[0]["ceiling_precision"], 12/13)
        self.assertEqual(rows[1]["recall"], 1)

    def test_duplicate_pairs_rejected(self):
        with self.assertRaises(ValueError):
            measure([(1, 2), (1, 2)], {(1, 2)})

    def test_saved_ranking_against_second_label_file(self):
        import json
        root = ROOT / "SOLVENT"
        report = json.loads((root / "published_comparison.json").read_text())
        gold = {tuple(sorted(line.split(" TO "))) for line in
                (root / "gold_analogy_pairs.txt").read_text().splitlines()}
        self.assertEqual(len(gold), 259)
        ranking = [tuple(row["pair"]) for row in report["ranking"]]
        ids = sorted({p for pair in ranking for p in pair})
        self.assertEqual(len(ids), 50)
        self.assertEqual(set(ranking), set(itertools.combinations(ids, 2)))
        self.assertEqual(report["rows"], measure(ranking, gold))
