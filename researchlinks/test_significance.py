import itertools
import unittest
import numpy as np
from significance import exact_flip, holm, paired, verify
from scholar_transfer_check import metrics


class SignificanceTests(unittest.TestCase):
    def test_exact_vs_enumeration(self):
        for v in ([1,-1,2,2,0],[-1,-1,-1],[0,0],[1,-1],[.1,.2,.3,-.1]):
            totals=[sum(a*b for a,b in zip(v,sign)) for sign in itertools.product((-1,1),repeat=len(v))]
            self.assertAlmostEqual(exact_flip(v),sum(abs(x)>=abs(sum(v))-1e-10 for x in totals)/len(totals))

    def test_weighting_and_pairing(self):
        t=paired([1,1,1,0],[0,0,0,1],['a','a','a','b'])
        self.assertEqual(t['delta'],.5)
        self.assertEqual(t['clusters'],2)
        self.assertEqual(t['ci95'],[-1.,1.])
        self.assertEqual(paired([1,0],[1,0],['a','b'])['ci95'],[0.,0.])

    def test_holm(self):
        tests=[dict(p=p) for p in [.045,.003,.04,.6]]
        holm(tests)
        np.testing.assert_allclose([t['holm'] for t in tests],[.12,.012,.12,.6])

    def test_published_sample_reproduction(self):
        first=verify()[0]
        self.assertEqual(first['n'],104)
        self.assertAlmostEqual(first['delta'],9/104)

    def test_scholar_metric(self):
        result=metrics({'a':.3,'b':.4,'c':.1},{'a'},{'b','c'})
        self.assertEqual(result['rr'],.5)
        self.assertEqual(result['pairwise'],.5)
