import unittest
import numpy as np
from structured_search import evidence, role_scores, rerank, inspect
from scientific_benchmark import project_test,scores,lock
from scientific_inputs import SCH, inputs
import json


class EvidenceTests(unittest.TestCase):
    def test_original_spans(self):
        text='The goal is prediction. We applied a model. Data were sparse. Accuracy improved.'
        r=evidence(text)
        self.assertEqual(r['constraint'],'Data were sparse.')
        self.assertEqual(r['method'],'We applied a model.')
        self.assertEqual(r['outcome'],'Accuracy improved.')
        self.assertTrue(all(s in text for s in r.values()))

    def test_absent_evidence(self):
        paper=evidence('A general paper.')
        self.assertIsNone(paper['method'])
        self.assertIsNone(paper['outcome'])
        q=evidence('How to test a theory?',True)
        lookup={q['problem']:np.ones(1),paper['problem']:np.ones(1)}
        parts=role_scores(q,[paper,paper],lookup)
        self.assertNotIn('constraint',parts)
        self.assertTrue(all(np.allclose(x,0) for x in parts.values()))
        np.testing.assert_array_equal(rerank(q,[paper,paper],lookup,[2,1])[0],[0,1])
        with self.assertRaises(ValueError): rerank(q,[paper,paper],lookup,[1,1])

    def test_rank_and_ties(self):
        self.assertEqual(scores([1,2,3,4],{2,4})['rr'],.5)
        self.assertEqual(scores([1,2,3,4],{2,4})['hit1'],0)
        self.assertEqual(scores(list(range(20)),{10})['hit10'],0)
        self.assertEqual(project_test([1,.5],[1,.5])['p'],1.)

    def test_protocol(self):
        self.assertEqual(len(lock()),64)

    def test_author_holdout(self):
        dev=set(json.loads((SCH/'probe_manifest.json').read_text())['dev_ids'])
        q,docs=inputs('scholar')
        self.assertFalse(set(q)&dev)
        self.assertEqual(len(q),175)
        self.assertEqual(len(docs),2199)
