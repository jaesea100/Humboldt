import json
import unittest
from collections import Counter
from blind_llm import check, read, rankings, DIR


class BlindRankingTests(unittest.TestCase):
    def test_require_permutation(self):
        check('CBA')
        for s in ('AAA','AB','BCX','ABCC'):
            with self.assertRaises(ValueError):check(s)

    def test_packets(self):
        self.assertEqual(len(rankings()),175)
        self.assertEqual(len(read()),175)
        for card in read():
            self.assertEqual(set(card),{'question','options'})
            self.assertEqual(len(card['options']),3)

    def test_exact_paired_test(self):
        data=json.loads((DIR/'results.json').read_text())
        self.assertEqual(len(set(r['query'] for r in data['rows'])),175)
        counts=Counter({0:1})
        total=0
        for r in data['rows']:
            a,b=r['llm']['rank'],r['bge']['rank']
            if a==b:continue
            self.assertLessEqual(max(a,b),3)
            # Reciprocal rank changes among the top three are multiples of 1/6.
            w=6//a-6//b
            total+=w
            new=Counter()
            for k,n in counts.items():
                new[k+w]+=n
                new[k-w]+=n
            counts=new
        self.assertAlmostEqual(total/6/175,data['primary']['delta'])
        exact=sum(n for k,n in counts.items() if abs(k)>=abs(total))/sum(counts.values())
        self.assertAlmostEqual(exact,data['primary']['p'],delta=.0015)
