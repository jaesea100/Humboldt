"""Stress-test the frozen models on the union of the previous 296 four-choice pools."""
import json
import numpy as np
from cpr_replication import PLAN, RESULT, DIR, ROOT, LOCK, load, digest, identity, texts
from transfer_rank import encoder, facets, features
from significance import paired, holm
from cpr_balanced import metrics

OUT=DIR/'large_pool.json'
PROTOCOL=dict(primary='Transfer vs BGE hit@10 on all 1184 candidates. Same 296 questions, one labeled target each.',
              secondary='Title, TF-IDF and equal reciprocal rank fusion (k=60) versus BGE; hit@1, hit@10, hit@50 and MRR. Holm across secondary contrasts.',
              caveat='Reused CPR training question sample. Other papers may also be relevant. No publication date filter or field exclusion.',
              inference='Paired field bootstrap and two-sided field sign swaps. Conditional on shared pool.')


def baseline(strings):
    with np.load(ROOT/'data/humboldt_abstract_index.npz',allow_pickle=False) as z:
        revision=json.loads(z['metadata'].item())['revision']
    # Recover the exact input ordering from the same tokenizer and batch size.
    from embed_query import MODEL
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    order=sorted(range(len(strings)),key=lambda j:len(tok.encode(strings[j],truncation=False,verbose=False)))
    vec=np.empty((len(strings),1024),dtype=np.float32)
    for start in range(0,len(order),8):
        batch=order[start:start+8]
        path=DIR/'batches'/(digest(json.dumps([revision,[strings[i] for i in batch]]))+'.npy')
        vec[batch]=np.load(path,allow_pickle=False)
    assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4)
    return vec[::5] @ vec.reshape(-1,5,1024)[:,1:].reshape(-1,1024).T


def ranks(scores, ids):
    # Equal scores use corpus IDs, independent of each target's position.
    if not np.isfinite(scores).all(): raise ValueError('Invalid similarities')
    return np.argsort(np.lexsort((np.broadcast_to(ids,scores.shape),-scores),axis=1),axis=1)+1


def summarize(rankings, fields):
    measures={k:{**{f'hit{n}':(r<=n).astype(float) for n in [1,10,50]},'mrr':1/r} for k,r in rankings.items()}
    tests=[]
    for k in ('transfer','title','tfidf','fusion'):
        for metric in ('hit10','hit1','hit50','mrr'):
            tests.append(dict(model=k,metric=metric,**paired(measures[k][metric],measures['bge'][metric],fields)))
    holm(tests[1:])
    return tests


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    lock=json.loads(LOCK.read_text())
    plan=json.loads(PLAN.read_text())
    previous=json.loads(RESULT.read_text())
    assert plan['model']==digest(LOCK.read_text()) and lock['sha256']==identity()
    assert previous['plan']==digest(PLAN.read_text())
    if OUT.exists(): raise FileExistsError(OUT)
    spec=dict(protocol=PROTOCOL,source=previous['plan'],script=digest(open(__file__).read()))
    specfile=DIR/'large_pool_plan.json'
    if specfile.exists(): assert json.loads(specfile.read_text())==spec
    else: specfile.write_text(json.dumps(spec,indent=2))
    rows,docs=load()
    items=plan['items']
    for r in items: r['problem']=rows[r['query_id']]['query']
    ids=np.array([i for r in items for i in r['ids']])
    assert len(set(ids))==len(ids)==1184
    strings=texts(items,docs)
    questions=strings[::5]
    papers=[docs[i] for i in ids]
    bge=baseline(strings)
    tf=TfidfVectorizer(stop_words='english',sublinear_tf=True)
    mat=tf.fit_transform(['. '.join(p) for p in papers])
    lexical=(tf.transform(questions)@mat.T).toarray()
    model=encoder()
    spans=[facets(a) for _,a in papers]
    unique=list(dict.fromkeys(questions+[s for (t,_),(p,m) in zip(papers,spans) for s in (t or p,p,m or p)]))
    vec=model.encode(unique,batch_size=24,normalize_embeddings=True,show_progress_bar=False)
    lookup=dict(zip(unique,vec))
    class Cached:
        def encode(self,texts,**kwargs):return np.array([lookup[t] for t in texts])
    transfer,title=[],[]
    for q in questions:
        x=features(Cached(),[(q,papers)])
        transfer.append(x@lock['weights'])
        title.append(x[:,[0,3]]@lock['title_weights'])
    scores=dict(bge=bge,transfer=np.array(transfer),title=np.array(title),tfidf=lexical)
    for j,row in enumerate(previous['rows']):
        assert items[j]['query_id']==row['query_id']
        for k in ('bge','transfer','title'):
            assert metrics(scores[k][j,4*j:4*j+4])==row[k], (k,j)
    orders={k:ranks(v,ids) for k,v in scores.items()}
    orders['fusion']=ranks(1/(60+orders['transfer'])+1/(60+orders['bge']),ids)
    chosen={k:v[np.arange(len(items)),4*np.arange(len(items))] for k,v in orders.items()}
    results=summarize(chosen,[r['field'] for r in items])
    output=dict(spec=spec,tests=results,rows=[dict(query_id=r['query_id'],field=r['field'],
                **{k:int(v[j]) for k,v in chosen.items()}) for j,r in enumerate(items)])
    with OUT.open('x') as f:json.dump(output,f,indent=2)
    for k,v in chosen.items():print(k,[(v<=n).sum() for n in (1,10,50)],np.median(v))
    print(results[0])


if __name__=='__main__':main()
