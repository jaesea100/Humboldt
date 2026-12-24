import unittest
import numpy as np
from cpr_large_pool import ranks, summarize


class PoolTests(unittest.TestCase):
    def test_order_independent_tie_break(self):
        ids=np.array([404,505,101,202])
        s=np.array([[.4,.2,.4,.8],[.1,.3,.2,.4]])
        r=ranks(s,ids)
        np.testing.assert_array_equal(r,[[3,4,2,1],[4,2,3,1]])
        p=[2,1,3,0]
        np.testing.assert_array_equal(ranks(s[:,p],ids[p]),r[:,p])

    def test_bad_score(self):
        with self.assertRaises(ValueError): ranks(np.array([[.1,np.nan]]),[1,2])

    def test_cutoffs_and_secondary_adjustment(self):
        ranked={name:np.array([10,11,50,51]) for name in ('transfer','title','tfidf','fusion','bge')}
        tests=summarize(ranked,['a','a','b','b'])
        self.assertEqual(len(tests),16)
        self.assertEqual(tests[0]['a'],.25)
        self.assertEqual(tests[2]['a'],.75)
        self.assertNotIn('holm',tests[0])
        self.assertTrue(all(t['holm']==1 for t in tests[1:]))

class RerankTests(unittest.TestCase):
    def test_shortlist_membership_and_ties(self):
        from cpr_shortlist import reorder
        ids=np.array([40,20,10,30,90])
        selected=np.array([0,3,2])
        new=reorder(selected,np.array([.8,.1,.8]),ids)
        np.testing.assert_array_equal(new,[2,0,3])
        self.assertEqual(set(selected),set(new))

    def test_stored_hit_rates(self):
        from cpr_large_pool import OUT
        import json
        with OUT.open() as f:
            data=json.load(f)
        self.assertEqual(len(data['rows']),296)
        for t in data['tests']:
            if t['metric']=='hit10':
                rate=sum(r[t['model']]<=10 for r in data['rows'])/len(data['rows'])
                self.assertAlmostEqual(rate,t['a'])
