import json
from pathlib import Path
import tempfile
import unittest
from cpr_balanced import metrics, STRATA
from cpr_eval import evaluate, validate, check_file


def fixture():
    return dict(query_id="test", field="field", query="Research question",
                pos=dict(cid=0,text="Positive paper"),
                negs=[dict(cid=i+1,text="Other paper",stratum=STRATA[i//50]) for i in range(150)])


class CPRTests(unittest.TestCase):
    def test_no_position_advantage(self):
        tied = evaluate([1.]*151)
        self.assertAlmostEqual(tied["recall@10"],10/151)
        self.assertAlmostEqual(tied["mrr@10"],sum(1/k for k in range(1,11))/151)
        self.assertEqual(metrics([0]*4)["top1"],.25)
        self.assertEqual(metrics([0]*4)["pairwise"],.5)

    def test_tied_at_cutoff(self):
        out = evaluate([.5]+[1]*9+[.5]+[0]*140)
        self.assertEqual(out["recall@10"],.5)
        self.assertEqual(out["mrr@10"],.05)
        self.assertEqual(out["recall@5"],0)
        self.assertEqual(evaluate([0]+[1]*150)["mrr@10"],0)

    def test_distractors(self):
        out = metrics([.5,.2,.5,.8])
        self.assertEqual([out[s] for s in STRATA],[1,.5,0])
        self.assertEqual(out["top1"],0)

    def test_bad_data(self):
        self.assertEqual(len(validate(fixture())),152)
        for change in [dict(cid=0),dict(stratum="other"),dict(text=" ")]:
            r = fixture()
            r["negs"][0].update(change)
            with self.assertRaises(ValueError):
                validate(r)
        for scores in [[0]*150,[float("nan")]+[1]*150]:
            with self.assertRaises(ValueError):
                evaluate(scores)

    def test_require_complete_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.jsonl"
            p.write_text(json.dumps(fixture())+"\n")
            with self.assertRaises(ValueError):
                check_file(p)
