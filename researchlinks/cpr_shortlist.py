"""Exploratory second-stage test. Preserve BGE's ten candidates, change order only."""
import json
import numpy as np
from cpr_large_pool import OUT,baseline,ranks
from cpr_transfer import LOCK, identity, REPORT
from cpr_transfer_split import SPLIT,CACHE,load,texts,digest
from cpr_replication import DIR, PLAN
from transfer_rank import features,encoder
from significance import paired, holm

def reorder(indices, scores, ids):
    return indices[np.lexsort((ids[indices],-scores))]


def check(items,docs,vec,model,weights,reference=None):
    ids=np.array([i for r in items for i in r['ids']])
    ordered=ranks(vec,ids)
    selection=np.argsort(ordered,axis=1)[:,:10]
    groups=[(r['problem'],[docs[ids[j]] for j in candidates]) for r,candidates in zip(items,selection)]
    x=features(model,groups).reshape(len(items),10,-1)
    scores=x@weights
    records=[]
    for j,r in enumerate(items):
        target=j*4
        original=int(ordered[j,target])
        if reference is not None:
            assert reference[j]['query_id']==r['query_id'] and reference[j]['bge']==original
        chosen=reorder(selection[j],scores[j],ids)
        after=chosen.tolist().index(target)+1 if original<=10 else original
        assert (after<=10)==(original<=10)
        records.append(dict(query_id=r['query_id'],field=r['field'],bge=original,reranked=after,
                            top10_ids=ids[selection[j]].tolist(),new_order=ids[chosen].tolist()))
    tests=[]
    for name,func in [('hit1',lambda n:int(n==1)),('mrr',lambda n:1/n)]:
        a,b=([func(r[k]) for r in records] for k in ('reranked','bge'))
        tests.append(dict(metric=name,**paired(a,b,[r['field'] for r in records])))
    return dict(rows=records,tests=tests)


def main():
    dest=DIR/'shortlist.json'
    if dest.exists(): raise FileExistsError(dest)
    lock=json.loads(LOCK.read_text())
    assert lock['sha256']==identity()
    rows,docs=load()
    a=json.loads(PLAN.read_text())['items']
    b=json.loads(SPLIT.read_text())['test']
    assert set(i for r in a for i in r['ids']).isdisjoint(i for r in b for i in r['ids'])
    for r in a+b:r['problem']=rows[r['query_id']]['query']
    v=baseline(texts(a,docs))
    with np.load(CACHE,allow_pickle=False) as z:
        assert z['hashes'].tolist()==[digest(s) for s in texts(b,docs)]
        w=z['vectors'].reshape(-1,5,1024)
        w=w[:,0]@w[:,1:].reshape(-1,1024).T
    model=encoder()
    result={}
    for name,items,vectors,ref in [('replication',a,v,json.loads(OUT.read_text())['rows']),('original',b,w,None)]:
        result[name]=check(items,docs,vectors,model,lock['weights'],ref)
    holm([t for d in result.values() for t in d['tests']])
    for name,d in result.items(): print(name,d['tests'])
    with dest.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
