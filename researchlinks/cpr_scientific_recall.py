"""Fresh official CPR shared-pool scientific recall comparison with cached BGE."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from cpr_chat_official import SOURCE, OUT as PRIOR, text
from embed_query import RETRIEVAL_PREFIX
from fresh_index import digest_file
from scientific_embed import key
from significance import paired

OUT = PRIOR.parent / 'scientific_recall'
PLAN = OUT / 'plan.json'
RESULT = OUT / 'results.json'


def sources():
    docs = {r['corpusid']: r for r in map(json.loads, (SOURCE/'papers.jsonl').open())}
    queries = {r['query_id']: r for r in map(json.loads, (SOURCE/'eval.jsonl').open())}
    prior = json.loads((PRIOR/'plan.json').read_text())
    return docs, queries, prior


def make_plan(docs, queries, prior):
    old_queries = {r['query_id'] for r in prior['items']}
    old_texts = {' '.join(queries[q]['query'].split()).casefold() for q in old_queries}
    old_ids = {pid for r in prior['items'] for pid in r['ids']}
    old_documents = {text(docs[pid]).casefold() for pid in old_ids}
    chosen = []
    for q, row in sorted(queries.items()):
        target = row['positive']['corpusid']
        normalized = ' '.join(row['query'].split()).casefold()
        if (q in old_queries or normalized in old_texts or target in old_ids or not docs[target].get('abstract')
                or text(docs[target]).casefold() in old_documents or target == row['q_corpusid']):
            continue
        chosen.append({'query_id': q, 'field': row['field'], 'target': target, 'source': row['q_corpusid']})
        old_texts.add(normalized)
    candidates = sorted(old_ids | {r['target'] for r in chosen})
    return {'inputs': {p.name: digest_file(p) for p in (SOURCE/'eval.jsonl', SOURCE/'papers.jsonl')},
            'prior_plan_hash': digest_file(PRIOR/'plan.json'), 'candidate_ids': candidates, 'items': chosen,
            'protocol': ('All eligible previously unused official CPR queries with released abstracts for their targets, '
                'excluding old question text and target IDs or exact normalized target text in the prior official sample. '
                'Shared pool of all previously cached official papers and all new eligible targets. Query source paper excluded '
                'per question. BGE from frozen cached vectors and additional identical-encoder embeddings; '
                'English word TF-IDF (unigrams, stop words, sublinear term frequency); equal-weight RRF constant 60 '
                'over both full rankings. Primary Hit@20 difference fusion vs BGE; secondary MRR, Hit@1/10/50/100 '
                'and TF-IDF descriptive. Whole-field bootstrap and exact sign flips. All eligible queries retained. '
                'Constructed pool and positive-only labels; reused distractors, released-text availability selection, '
                'no historical date restriction. No tuning or exclusions after scoring.')}


def cached_vectors(plan, docs, queries, prior):
    from embed_query import QueryEncoder
    root = Path(__file__).resolve().parent
    with np.load(root/'data/humboldt_abstract_index.npz', allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].item())
    vectors = {}
    for i, item in enumerate(prior['items']):
        strings = [RETRIEVAL_PREFIX + queries[item['query_id']]['query']] + [text(docs[pid]) for pid in item['ids']]
        path = PRIOR/'bge'/f'{i:03d}-{key([meta["revision"], strings])}.npy'
        batch = np.load(path, allow_pickle=False)
        if batch.shape != (32,1024) or not np.allclose(np.linalg.norm(batch,axis=1),1,atol=1e-4):
            raise ValueError('Invalid prior BGE cache')
        for pid, vector in zip(item['ids'], batch[1:]):
            vectors.setdefault(pid, vector)
    todo = [('paper', pid, text(docs[pid])) for pid in plan['candidate_ids'] if pid not in vectors]
    todo += [('query', item['query_id'], RETRIEVAL_PREFIX+queries[item['query_id']]['query']) for item in plan['items']]
    cache = OUT/'bge'; cache.mkdir(exist_ok=True)
    encoder = None
    encoded_queries = {}
    for start in range(0, len(todo), 16):
        batch = todo[start:start+16]
        strings = [row[2] for row in batch]
        path = cache/f'{start:05d}-{key([meta["revision"], strings])}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                arr, truncated = data['vectors'], int(data['truncated'])
        else:
            if encoder is None:
                encoder = QueryEncoder(meta); encoder._load()
            model = encoder.model
            truncated = sum(len(model.tokenizer.encode(s,truncation=False,verbose=False)) > model.max_seq_length for s in strings)
            arr = model.encode(strings,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
            temp = path.with_suffix('.tmp.npz')
            np.savez(temp,vectors=arr,truncated=truncated);temp.replace(path)
        if arr.shape != (len(batch),1024) or not np.isfinite(arr).all() or not np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-4):
            raise ValueError('Invalid BGE checkpoint')
        for (kind, identifier, _), vector in zip(batch,arr):
            (vectors if kind=='paper' else encoded_queries)[identifier] = vector
        print(f'BGE cached or embedded {min(start+len(batch),len(todo))}/{len(todo)}',flush=True)
    return np.stack([vectors[pid] for pid in plan['candidate_ids']]), np.stack([encoded_queries[r['query_id']] for r in plan['items']])


def score(plan, docs, queries, prior):
    ids = plan['candidate_ids']
    papers, question_vectors = cached_vectors(plan, docs, queries, prior)
    lexical = TfidfVectorizer(stop_words='english',sublinear_tf=True)
    mat = lexical.fit_transform(text(docs[pid]) for pid in ids)
    lexical_queries = lexical.transform(queries[r['query_id']]['query'] for r in plan['items'])
    rows = []
    for i, item in enumerate(plan['items']):
        dense = papers @ question_vectors[i]
        sparse = (lexical_queries[i] @ mat.T).toarray().ravel()
        eligible = [j for j, pid in enumerate(ids) if pid != item['source']]
        def order(scores):
            return sorted(eligible,key=lambda j:(-float(scores[j]),ids[j]))
        bge_order, tf_order = order(dense), order(sparse)
        fused = np.zeros(len(ids))
        for ranking in (bge_order, tf_order):
            fused[ranking] += 1/(60+np.arange(1,len(ranking)+1))
        rankings = {'bge':bge_order,'tfidf':tf_order,'fusion':order(fused)}
        target = ids.index(item['target'])
        rows.append({'query_id':item['query_id'],'field':item['field'],
                     **{name:ranking.index(target)+1 for name, ranking in rankings.items()}})
    summary = {name:{'mrr':float(np.mean([1/r[name] for r in rows])),
                    **{f'hit@{k}':float(np.mean([r[name]<=k for r in rows])) for k in (1,10,20,50,100)}}
               for name in ('bge','tfidf','fusion')}
    comparison = paired([r['fusion']<=20 for r in rows],[r['bge']<=20 for r in rows],[r['field'] for r in rows])
    return {'plan_hash':digest_file(PLAN),'candidate_count':len(ids),'query_count':len(rows),
            'summary':summary,'primary_comparison':comparison,'rows':rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=('freeze','score'));args=parser.parse_args()
    docs, queries, prior = sources(); frozen = make_plan(docs,queries,prior); OUT.mkdir(exist_ok=True)
    if args.command=='freeze':
        with PLAN.open('x') as f:json.dump(frozen,f,indent=2)
        print(f'Frozen {len(frozen["items"])} questions and {len(frozen["candidate_ids"])} candidates')
    else:
        if frozen!=json.loads(PLAN.read_text()) or RESULT.exists():raise ValueError('Frozen plan changed or existing result')
        result=score(frozen,docs,queries,prior)
        with RESULT.open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
