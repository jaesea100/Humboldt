"""Independent, fixed-size CPR train replication with the previously locked ranker."""
from cpr_transfer import LOCK, identity, inputs, metrics, features, encoder
from cpr_transfer_split import DATA, ROOT, load, split, members, norm, texts, digest
from cpr_balanced import STRATA
from embed_query import QueryEncoder
import numpy as np
from collections import Counter, defaultdict
import json
import gc

DIR=DATA/'replication'
PLAN=DIR/'plan.json'
RESULT=DIR/'results.json'


def select(rows, docs):
    prior=json.loads((DATA/'tfidf_subset_dev_results.json').read_text())
    blocked=set(prior['dev_ids']+prior['reserved_ids'])|{r['query_id'] for group in split(rows,docs) for r in group}
    used=set().union(*(members(rows[q]) for q in blocked))
    queries={norm(rows[q]['query']) for q in blocked}
    abstracts={norm(docs[i][1]) for i in used if i in docs}
    pools=defaultdict(list)
    for q,r in rows.items():
        if members(r)&used or not norm(r['query']) or norm(r['query']) in queries:
            continue
        if any(norm(docs[i][1]) in abstracts for i in members(r) if i in docs):
            continue
        pos=r['positive']['corpusid']
        groups=defaultdict(list)
        for n in r['negatives']:
            if n['corpusid'] in docs:
                groups[n['stratum']].append(n['corpusid'])
        if pos not in docs or not all(groups[g] for g in STRATA):
            continue
        ids=[pos]+[min(groups[g],key=lambda i:digest(f'{q}/{i}')) for g in STRATA]
        if len(set(ids+[r['q_corpusid']]))!=5 or len({norm(docs[i][1]) for i in ids})!=4:
            continue
        pools[r['field']].append(dict(query_id=q,field=r['field'],ids=ids))
    chosen=[]
    for field in sorted(pools,key=lambda f:(len(pools[f]),f)):
        count=0
        for item in sorted(pools[field],key=lambda r:digest(r['query_id'])):
            row=rows[item['query_id']]
            q=norm(row['query'])
            ids=members(row)
            bodies={norm(docs[i][1]) for i in ids if i in docs}
            if ids&used or q in queries or bodies&abstracts:
                continue
            chosen.append(item)
            queries.add(q)
            used.update(ids)
            abstracts.update(bodies)
            count+=1
            if count==12:
                break
    if len(set(r['field'] for r in chosen))!=26:
        raise ValueError('Missing fields')
    return chosen


def prepare():
    lock=json.loads(LOCK.read_text())
    assert lock['sha256']==identity()
    rows,docs=load()
    items=select(rows,docs)
    plan=dict(primary='Mean top1 difference transfer minus BGE, each question weighted equally.',
              inference='Resample whole fields, 20000 paired percentile bootstrap draws seed 20261221. Two-sided field sign permutation p. Holm correction for secondary family.',
              rule='Up to 12 unused questions per field. No refitting or optional stopping. CPR train only.',
              model=digest(LOCK.read_text()),script=digest(open(__file__).read()),items=items)
    DIR.mkdir(exist_ok=True)
    if PLAN.exists():
        assert json.loads(PLAN.read_text())==plan
    else:
        PLAN.write_text(json.dumps(plan,indent=2))
    print(len(items),Counter(r['field'] for r in items),flush=True)
    for r in items:
        r['problem']=rows[r['query_id']]['query']
    return items,docs,lock


def baseline(strings):
    with np.load(ROOT/'data/humboldt_abstract_index.npz',allow_pickle=False) as z:
        meta=json.loads(z['metadata'].item())
    enc=QueryEncoder(meta,device='cpu')
    enc._load()
    model=enc.model
    lengths=[len(model.tokenizer.encode(s,truncation=False,verbose=False)) for s in strings]
    order=sorted(range(len(strings)),key=lengths.__getitem__)
    vec=np.empty((len(strings),1024),dtype=np.float32)
    batches=DIR/'batches'
    batches.mkdir(exist_ok=True)
    for start in range(0,len(strings),8):
        batch=order[start:start+8]
        data=[strings[i] for i in batch]
        path=batches/(digest(json.dumps([meta['revision'],data]))+'.npy')
        if not path.exists():
            v=model.encode(data,normalize_embeddings=True,show_progress_bar=False)
            tmp=path.with_suffix('.tmp.npy')
            np.save(tmp,v)
            tmp.replace(path)
        vec[batch]=np.load(path,allow_pickle=False)
        if start%160==0: print('BGE',start,len(strings),flush=True)
    assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4)
    v=vec.reshape(-1,5,1024)
    return np.einsum('ij,ikj->ik',v[:,0],v[:,1:]),sum(n>512 for n in lengths)


def main():
    items,docs,lock=prepare()
    if RESULT.exists(): return
    bge,truncated=baseline(texts(items,docs))
    gc.collect()
    print('Computing locked transfer scores',flush=True)
    model=encoder()
    parts=[]
    for j in range(0,len(items),32):
        parts.append(features(model,inputs(items[j:j+32],docs)))
    x=np.concatenate(parts).reshape(len(items),4,-1)
    scores=dict(bge=bge,title=x[:,:,[0,3]]@lock['title_weights'],transfer=x@lock['weights'])
    assert all(np.isfinite(v).all() for v in scores.values())
    records=[dict(query_id=r['query_id'],field=r['field'],**{m:metrics(v[j]) for m,v in scores.items()}) for j,r in enumerate(items)]
    out=dict(plan=digest(PLAN.read_text()),bge_truncated=truncated,rows=records)
    with RESULT.open('x') as f: json.dump(out,f,indent=2)
    print('Saved',len(records),flush=True)


if __name__=='__main__': main()
