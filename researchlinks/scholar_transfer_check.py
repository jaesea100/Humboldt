"""Exploratory out-of-domain check on the existing 32 closed author-judged pools."""
import json
import math
from cpr_transfer import LOCK, identity
from cpr_balanced import DATA
from transfer_rank import features,encoder
from significance import paired, holm

BASE=DATA.parent/'ScholarCatalyst'


def metrics(scores,pos,neg):
    order=sorted(pos|neg,key=lambda p:(-scores[p],p))
    rr=1/next(i for i,p in enumerate(order,1) if p in pos)
    dcg=sum(1/math.log2(i+1) for i,p in enumerate(order[:5],1) if p in pos)
    ideal=sum(1/math.log2(i+1) for i in range(1,min(5,len(pos))+1))
    wins=sum(1.0 if scores[p]>scores[n] else 0.5 if scores[p]==scores[n] else 0.
             for p in pos for n in neg)/(len(pos)*len(neg))
    return dict(rr=rr,ndcg5=dcg/ideal,pairwise=wins)


def main():
    lock=json.loads(LOCK.read_text())
    assert lock['sha256']==identity()
    ref=json.loads((BASE/'closed_pool_dev_results.json').read_text())['rows']
    ids=[r['query_id'] for r in ref]
    assert ids==json.loads((BASE/'probe_manifest.json').read_text())['dev_ids']
    with (BASE/'queries.jsonl').open() as f:
        questions={r['id']:r['question'] for r in map(json.loads,f) if r['id'] in ids}
    with (BASE/'core_query.jsonl').open() as f:
        labels={r['query_id']:({p['id'] for p in r['positive_docs']},set(r['hard_negatives']))
                for r in map(json.loads,f) if r['query_id'] in ids}
    pools=[sorted(set.union(*labels[q])) for q in ids]
    needed=set().union(*pools)
    with (BASE/'corpus.jsonl').open() as f:
        docs={r['id']:(r.get('title'),r['text']) for r in map(json.loads,f) if r['id'] in needed}
    assert len(docs)==len(needed)==433
    groups=[(questions[q],[docs[i] for i in pool]) for q,pool in zip(ids,pools)]
    scores=features(encoder(),groups)@lock['weights']
    j=0
    for row,pool in zip(ref,pools):
        pos,neg=labels[row['query_id']]
        assert not pos&neg and len(pos)==row['positive_count'] and len(neg)==row['negative_count']
        row['transfer']=metrics(dict(zip(pool,scores[j:j+len(pool)])),pos,neg)
        j+=len(pool)
    tests=[]
    for b in ['raw','cue','cross']:
        for metric in ['rr','ndcg5','pairwise']:
            tests.append(dict(baseline=b,metric=metric,**paired([r['transfer'][metric] for r in ref],
                                                         [r[b][metric] for r in ref],ids)))
    holm(tests)
    (BASE/'transfer_check.json').write_text(json.dumps(dict(rows=ref,tests=tests),indent=2))
    print(tests[:3])


if __name__=='__main__':main()
