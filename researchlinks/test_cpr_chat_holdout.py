import unittest,json
import cpr_chat_holdout as h

class Holdout(unittest.TestCase):
    def test_disjoint(self):
        rows,docs=h.load()
        plan=h.read('plan')
        self.assertEqual(plan['items'],h.select(rows,docs))
        p=json.loads((h.DATA/'tfidf_subset_dev_results.json').read_text())
        ids=set(p['dev_ids']+p['reserved_ids'])
        for group in [*json.loads((h.DATA/'transfer_split.json').read_text()).values(),
                      json.loads((h.DATA/'replication/plan.json').read_text())['items'],
                      json.loads((h.DATA/'balanced_train_results.json').read_text())['rows']]:
            ids.update(i['query_id'] for i in group)
        used=set().union(*(h.members(rows[q]) for q in ids))
        text={h.norm(rows[q]['query']) for q in ids}
        for item in plan['items']:
            r=rows[item['query_id']]
            self.assertFalse(used & h.members(r))
            self.assertNotIn(h.norm(r['query']),text)
            used.update(h.members(r))
            text.add(h.norm(r['query']))
            self.assertEqual(len(set(item['ids'])),4)
            self.assertEqual(item['ids'][0],r['positive']['corpusid'])
