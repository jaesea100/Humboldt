"""Frozen matched evaluation. All methods see the same candidate text and IDs."""
import sys
import json
import hashlib
import numpy as np
from scientific_inputs import ROOT, SCH, BASE, inputs
from scientific_embed import key
from structured_search import evidence, rerank
from transfer_rank import encoder, REVISION
from significance import paired, holm
from scholar_transfer_check import metrics

PROTOCOL=dict(cpr='296 reused CPR questions, 1184 papers. Primary hit@10. Exploratory.',
              scholar='175 reserved author projects, supplied judged pools only. Primary MRR.',
              models='SPECTER2 query + proximity CLS negative L2, structured BGE top 50 vs BGE cosine.',
              inference='Two sided swaps, paired percentile intervals, Holm over four comparisons. Fixed algorithms, no tuning.',
              versions=REVISION)


def lock():
    src=['scientific_inputs','scientific_embed','structured_search','scientific_benchmark','transfer_rank',
         'representation','significance','scholar_transfer_check']
    hashes={f:hashlib.sha256((BASE.parent/(f+'.py')).read_bytes()).hexdigest() for f in src}
    spec=dict(protocol=PROTOCOL,hashes=hashes)
    path=ROOT/'protocol.json'
    if path.exists():
        if json.loads(path.read_text())!=spec:raise ValueError('Protocol changed')
    else:
        with path.open('x') as f:json.dump(spec,f,indent=2)
    return key(spec)


def matrices(task,questions,papers):
    def vectors(kind):
        with np.load(ROOT/f'{task}_{kind}.npz',allow_pickle=False) as data:
            assert str(data['fingerprint'].item())==key([list(questions.items()),list(papers.items())])
            return data['queries'],data['papers']
    sq,sp=vectors('specter')
    # Negated squared Euclidean distance is monotone in negated L2.
    specter=2*(sq@sp.T)-(sq**2).sum(axis=1)[:,None]-(sp**2).sum(axis=1)[None,:]
    if task=='cpr':
        from cpr_large_pool import baseline
        docs=list(papers.values())
        strings=[s for i,q in enumerate(questions.values()) for s in [q]+['. '.join(x) for x in docs[4*i:4*i+4]]]
        bge=baseline(strings)
    else:
        bq,bp=vectors('bge')
        bge=bq@bp.T
    assert np.isfinite(specter).all() and np.isfinite(bge).all()
    return bge,specter


def units(task,questions,papers):
    if task=='cpr':
        plan=json.loads((BASE/'CPR/replication/plan.json').read_text())
        return {r['query_id']:(r['field'],set(papers),{r['ids'][0]}) for r in plan['items']}
    out={}
    with (SCH/'core_query.jsonl').open() as f:
        for r in map(json.loads,f):
            q=r['query_id']
            if q not in questions:continue
            pos={p['id'] for p in r['positive_docs']}
            neg=set(r['hard_negatives'])
            assert pos and neg and not pos&neg and pos|neg<=papers.keys()
            out[q]=(q,pos|neg,pos)
    assert set(out)==set(questions)
    return out


def role_vectors(task,questions,papers):
    qs={i:evidence(q,True) for i,q in questions.items()}
    docs={i:evidence(t) for i,(_,t) in papers.items()}
    strings=list(dict.fromkeys(s for d in [*qs.values(),*docs.values()] for s in d.values() if s))
    path=ROOT/f'{task}_evidence.npz'
    if not path.exists():
        model=encoder()
        ordered=sorted(range(len(strings)),key=lambda j:len(strings[j]))
        vec=np.empty((len(strings),384),dtype=np.float32)
        for start in range(0,len(strings),192):
            indices=ordered[start:start+192]
            items=[strings[i] for i in indices]
            cache=ROOT/'cache'/(key([REVISION,items])+'.npy')
            if not cache.exists():
                a=model.encode(items,batch_size=24,normalize_embeddings=True,show_progress_bar=False)
                tmp=cache.with_suffix('.tmp.npy')
                np.save(tmp,a)
                tmp.replace(cache)
            vec[indices]=np.load(cache,allow_pickle=False)
            if start%960==0:print(task,'evidence',start,len(strings),flush=True)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,fingerprint=key(strings),vectors=vec)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as archive:
        assert archive['fingerprint'].item()==key(strings)
        vec=archive['vectors']
        assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4)
    return qs,docs,dict(zip(strings,vec))


def scores(order,pos):
    rank=next(j for j,p in enumerate(order,1) if p in pos)
    ranked={p:-j for j,p in enumerate(order)}
    return dict(rank=rank,hit1=int(rank==1),hit10=int(rank<=10),**metrics(ranked,pos,set(order)-pos))


def evaluate(task):
    signature=lock()
    path=ROOT/f'{task}_results.json'
    if path.exists(): raise FileExistsError(path)
    questions,papers=inputs(task)
    qs,docs,lookup=role_vectors(task,questions,papers)
    bge,specter=matrices(task,questions,papers)
    ix={i:k for k,i in enumerate(papers)}
    pools=units(task,questions,papers)
    rows=[]
    for j,q in enumerate(questions):
        group,pool,pos=pools[q]
        orders={m:sorted(pool,key=lambda i:(-a[j,ix[i]],i)) for m,a in [('bge',bge),('specter',specter)]}
        top=orders['bge'][:50]
        changes,_=rerank(qs[q],[docs[i] for i in top],lookup,top)
        orders['structured']=[top[k] for k in changes]+orders['bge'][50:]
        assert set(orders['structured'][:50])==set(top)
        rows.append(dict(query=q,group=group,size=len(pool),**{m:scores(order,pos) for m,order in orders.items()}))
    if task=='cpr':
        old=json.loads((BASE/'CPR/replication/large_pool.json').read_text())['rows']
        assert [(r['query_id'],r['bge']) for r in old]==[(r['query'],r['bge']['rank']) for r in rows]
    with path.open('x') as f:json.dump(dict(signature=signature,rows=rows),f,indent=2)


def project_test(a,b):
    diff=np.array(a)-np.array(b)
    rng=np.random.default_rng(20261221)
    ci=np.percentile(rng.choice(diff,(20000,len(a))).mean(axis=1),[2.5,97.5])
    count=0
    for _ in range(100):
        signs=2*rng.integers(0,2,(2000,len(a)),dtype=np.int8)-1
        count+=int(np.sum(np.abs((signs*diff).sum(axis=1))>=abs(diff.sum())-1e-10))
    return dict(a=float(np.mean(a)),b=float(np.mean(b)),delta=float(diff.mean()),
                ci95=ci.tolist(),p=(1+count)/200001)


def report():
    tests=[]
    for task,metric in [('cpr','hit10'),('scholar','rr')]:
        d=json.loads((ROOT/f'{task}_results.json').read_text())
        assert d['signature']==lock()
        rows=d['rows']
        for model in ('specter','structured'):
            a,b=([r[m][metric] for r in rows] for m in (model,'bge'))
            result=paired(a,b,[r['group'] for r in rows]) if task=='cpr' else project_test(a,b)
            tests.append(dict(task=task,metric=metric,model=model,**result))
    holm(tests)
    print(json.dumps(tests,indent=2))
    (ROOT/'comparisons.json').write_text(json.dumps(tests,indent=2))


if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='lock':print(lock())
    elif arg=='report':report()
    elif arg.startswith('cache-'):
        lock()
        task=arg.split('-')[1]
        role_vectors(task,*inputs(task))
    else:evaluate(arg)
