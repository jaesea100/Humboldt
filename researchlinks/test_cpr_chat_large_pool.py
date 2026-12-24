import json
import unittest

import numpy as np

import cpr_chat_large_pool as study
from significance import paired


class ChatLargePool(unittest.TestCase):
    def test_frozen_blinding_and_results(self):
        plan=json.loads(study.PLAN.read_text())
        packet_data=json.loads(study.PACKETS.read_text())
        key_data=json.loads(study.KEY.read_text())
        result=json.loads(study.RESULTS.read_text())
        choices=study.choices()
        self.assertEqual(plan["protocol"],study.PROTOCOL)
        self.assertEqual(len(packet_data["cards"]),296)
        self.assertEqual(packet_data["hash"],study.key(packet_data["cards"]))
        self.assertEqual(len(key_data["answers"]),len(choices),296)
        self.assertTrue(all(set(card)=={"question","options"} and len(card["options"])==3
                            for card in packet_data["cards"]))
        self.assertTrue(all(sorted(choice)==list("ABC") for choice in choices))
        self.assertEqual(result["counts"]["bge"],
                         {"hit@1":61,"hit@3":136,"hit@10":204,"hit@50":268})
        self.assertEqual(result["counts"]["chat"]["hit@3"],136)
        self.assertEqual(result["counts"]["chat"]["hit@10"],204)
        self.assertEqual(result["counts"]["chat"]["hit@50"],268)
        self.assertEqual(result["gains"]+result["losses"]+result["unchanged"],296)
        rows=result["rows"]
        fields=[r["field"] for r in rows]
        recomputed=paired([1/r["chat"] for r in rows],[1/r["bge"] for r in rows],fields)
        for name in ("a","b","delta","p"):
            self.assertTrue(np.isclose(recomputed[name],result["primary_mrr"][name]))
        comparisons=json.loads((study.OUT/"comparisons.json").read_text())["tests"]
        self.assertEqual(len(comparisons),12)
        self.assertEqual({t["model"] for t in comparisons},
                         {"specter","structured","transfer","title","tfidf","fusion"})
        self.assertTrue(all(t["delta"]>0 and t["holm"]<0.001 for t in comparisons))
