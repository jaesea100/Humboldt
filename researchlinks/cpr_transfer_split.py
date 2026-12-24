"""Prepare unseen CPR training rows and cache BGE vectors without evaluating them."""
import json
from collections import Counter
import numpy as np
from cpr_balanced import DATA, ROOT, digest, sample

SPLIT = DATA/'transfer_split.json'
CACHE = DATA/'transfer_bge.npz'


def load():
    with (DATA/'papers.jsonl').open() as f:
        docs = {p['corpusid']: (p['title'], p['abstract'].strip()) for p in map(json.loads,f)
                if p.get('title') and (p.get('abstract') or '').strip()}
    with (DATA/'train.jsonl').open() as f:
        rows = {r['query_id']:r for r in map(json.loads,f)}
    return rows, docs


def members(row):
    return {row['q_corpusid'],row['positive']['corpusid'],*(n['corpusid'] for n in row['negatives'])}


def norm(s):
    return ' '.join(s.lower().split())


def split(rows,docs):
    prior = json.loads((DATA/'tfidf_subset_dev_results.json').read_text())
    dev = json.loads((DATA/'balanced_train_results.json').read_text())['rows']
    blocked = set(prior['dev_ids'] + prior['reserved_ids']) | {r['query_id'] for r in dev}
    used = set().union(*(members(rows[q]) for q in blocked))
    seen = {norm(rows[q]['query']) for q in blocked}
    seen_text = {norm(docs[i][1]) for i in used if i in docs}
    eligible = [r for r in rows.values() if not members(r)&used and norm(r['query']) not in seen
                and all(norm(docs[i][1]) not in seen_text for i in members(r) if i in docs)]
    fresh = sample(eligible,docs,blocked)
    train = [dict(query_id=r['query_id'],problem=rows[r['query_id']]['query'],ids=r['ids'],field=r['field']) for r in dev]
    assert len(fresh)==104 and set(Counter(r['field'] for r in fresh).values())=={4}
    assert len({norm(r['problem']) for r in fresh})==104
    assert len({rows[r['query_id']]['q_corpusid'] for r in fresh})==104
    return train, fresh


def texts(items,docs):
    return [s for r in items for s in [r['problem']]+['. '.join(docs[i]) for i in r['ids']]]


def main():
    from embed_query import QueryEncoder
    rows,docs = load()
    train, fresh = split(rows,docs)
    manifest = json.dumps({k:[{x:r[x] for x in ('query_id','ids','field')} for r in data]
                           for k,data in [('fit',train),('test',fresh)]},indent=2)
    if SPLIT.exists() and SPLIT.read_text()!=manifest:
        raise ValueError('Split drift')
    SPLIT.write_text(manifest)
    strings = texts(fresh,docs)
    with np.load(ROOT/'data/humboldt_abstract_index.npz',allow_pickle=False) as z:
        meta=json.loads(z['metadata'].item())
    encoder=QueryEncoder(meta,device='cpu')
    encoder._load()
    model=encoder.model
    lengths=[len(model.tokenizer.encode(t,truncation=False,verbose=False)) for t in strings]
    order=sorted(range(len(strings)),key=lengths.__getitem__)
    vec=np.empty((len(strings),1024),dtype=np.float32)
    for start in range(0,len(order),8):
        batch=order[start:start+8]
        vec[batch]=model.encode([strings[j] for j in batch],normalize_embeddings=True,show_progress_bar=False)
        if start%80==0: print(start,len(order),flush=True)
    assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4)
    np.savez(CACHE,vectors=vec,lengths=lengths,hashes=[digest(t) for t in strings],revision=meta['revision'])


if __name__=='__main__':
    main()
