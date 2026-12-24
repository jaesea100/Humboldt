import unittest
from pathlib import Path
import json
import numpy as np
from transfer_rank import facets, rank_candidates, fit, features, FEATURES
from cpr_transfer import field_interval


class Fake:
    def encode(self, strings, **kwargs):
        x=np.array([[1.,float("estimate" in t),float("model" in t)] for t in strings])
        return x/np.linalg.norm(x,axis=1)[:,None]


class TransferTests(unittest.TestCase):
    def test_facets(self):
        a='Background material. The aim was to understand demand. We used a model to compare prices.'
        self.assertEqual(facets(a),('The aim was to understand demand.','We used a model to compare prices.'))
        # One sentence can report both purpose and an estimation method.
        joint='The aim was to estimate demand using a survey.'
        self.assertEqual(facets(joint),(joint,joint))
        self.assertEqual(facets('One short sentence.'),('One short sentence.',''))
        with self.assertRaises(ValueError):
            facets('  ')

    def test_permutation_without_labels(self):
        papers=[dict(id='b',title='Tools',abstract='We used a model to estimate costs.'),
                dict(id='a',title=None,abstract='Nothing relevant here.')]
        weights=np.zeros(len(FEATURES))
        weights[2]=1.
        args=(Fake(),weights)
        q='estimate with model'
        got=rank_candidates(q,papers,*args)
        self.assertEqual(got,rank_candidates(q,papers[::-1],*args))
        self.assertEqual(got[0]['id'],'b')
        self.assertIsNone(got[1]['method'])
        with self.assertRaises(ValueError):
            rank_candidates('',papers,*args)

    def test_fit_pairwise_direction(self):
        x=np.array([[[2.,1.],[1.,1.],[0.,1.]],[[1.,1.],[0.,1.],[0.,1.]]])
        weights=fit(x)
        self.assertGreater(weights[0],0)
        self.assertAlmostEqual(weights[1],0)
        np.testing.assert_allclose(weights,fit(x[:,[0,2,1],:]))

    def test_paired_fields(self):
        rows=[dict(field='x',transfer={'top1':1},base={'top1':0})]*4
        self.assertEqual(field_interval(rows,'base','top1')['interval'],[1.,1.])

    def test_disjoint(self):
        path=Path(__file__).parent/'data/CPR/transfer_split.json'
        data=json.loads(path.read_text())
        for key in ('ids','query_id'):
            def seen(items):
                return {p for r in items for p in (r[key] if key=='ids' else [r[key]])}
            self.assertFalse(seen(data['fit']) & seen(data['test']))
