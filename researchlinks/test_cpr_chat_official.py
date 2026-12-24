import json
import unittest
from collections import Counter

import numpy as np

import cpr_chat_official as study
from significance import paired


class ChatOfficialEval(unittest.TestCase):
    def test_frozen_selection_blinding_and_results(self):
        plan=json.loads(study.PLAN.read_text())
        packet_data=json.loads(study.PACKETS.read_text())
        key_data=json.loads(study.KEY.read_text())
        result=json.loads(study.RESULTS.read_text())
        choices=study.choices()

        self.assertEqual(plan["protocol"],study.PROTOCOL)
        self.assertEqual(len(plan["items"]),130)
        self.assertEqual(Counter(x["field"] for x in plan["items"]),
                         Counter({field:5 for field in set(x["field"] for x in plan["items"])}))
        self.assertEqual(len(set(x["field"] for x in plan["items"])),26)
        self.assertEqual(len(packet_data["cards"]),130)
        self.assertEqual(packet_data["hash"],study.key(packet_data["cards"]))
        self.assertEqual(len(key_data["answers"]),len(choices),130)
        self.assertTrue(all(set(card)=={"question","options"} and len(card["options"])==10
                            for card in packet_data["cards"]))
        self.assertTrue(all(sorted(choice)==list(study.LETTERS) for choice in choices))

        rows=result["rows"]
        fields=[r["field"] for r in rows]
        value=lambda row,method:1/row[method] if row[method]<=10 else 0
        mrr=paired([value(r,"chat") for r in rows],[value(r,"bge") for r in rows],fields)
        hit1=paired([r["chat"]==1 for r in rows],[r["bge"]==1 for r in rows],fields)
        for expected,actual in ((mrr,result["primary_mrr10"]),(hit1,result["hit1"])):
            for name in ("a","b","delta","p"):
                self.assertTrue(np.isclose(expected[name],actual[name]))

        self.assertEqual(result["counts"]["bge"],{"hit@1":14,"hit@5":23,"hit@10":39})
        self.assertEqual(result["counts"]["chat"],{"hit@1":28,"hit@5":36,"hit@10":39})
        self.assertEqual(result["gains"]+result["losses"]+result["unchanged"],130)
        self.assertGreater(result["primary_mrr10"]["ci95"][0],0)
        self.assertLess(result["primary_mrr10"]["p"],0.001)


if __name__=="__main__":
    unittest.main()
