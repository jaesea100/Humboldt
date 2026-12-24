import unittest
from representation import evidence_pass
class EvidenceTests(unittest.TestCase):
    def test_offsets_and_multiple_cues(self):
        text = "  A threshold causes a change. The response increases under load.  "
        result = evidence_pass(text)
        self.assertIsNone(result["family"])
        self.assertEqual(len(result["evidence"]), 2)
        for item in result["evidence"]:
            self.assertEqual(text[item["start"]:item["end"]], item["text"])
        self.assertIn("causal language", result["evidence"][0]["cues"])
        self.assertIn("change language", result["evidence"][1]["cues"])
    def test_abstention_and_missing(self):
        self.assertEqual(evidence_pass("A model was studied.")["evidence"], [])
        self.assertEqual(evidence_pass(None)["evidence"], [])
        self.assertEqual(evidence_pass("")["family_status"], "unassigned")
if __name__ == "__main__": unittest.main()
