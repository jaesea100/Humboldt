"""Publish the real snapshot and compare live Qdrant retrieval with exact NumPy."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from app_v2 import CORPUS_PATH, INDEX_PATH, RAW
from fresh_index import load_index
from qdrant_sync import publish
from retrieval import QdrantBackend
from rank_abstracts import rank


def evaluate(url, collection, output):
    if output.exists():
        raise FileExistsError(output)
    ids, vectors, meta = load_index(INDEX_PATH, CORPUS_PATH)
    fields = json.loads((RAW/'humboldt_crossfield_labels.json').read_text())['fields']
    with httpx.Client(timeout=120) as client:
        version = client.get(url).json()
        snapshot = publish(url,collection,client,ids,vectors,meta,fields,batch_size=128)
        backend = QdrantBackend(url,collection,meta['revision'],ids,source_sha256=meta['source_sha256'],client=client)
        available = [i for i,pid in enumerate(ids) if fields.get(pid)]
        rng = np.random.default_rng(20261223)
        chosen = rng.choice(available,size=64,replace=False)
        rows = []
        for i in chosen:
            pid = ids[i]
            vector = vectors[i]
            for scope in ('all','cross'):
                field = fields[pid] if scope == 'cross' else None
                expected = rank(ids,vectors,vector,fields,scope,field,[pid],limit=20)
                start = perf_counter()
                found = backend.query(vector,scope,field,[pid],limit=20)
                elapsed = (perf_counter()-start)*1000
                if len(found)!=20 or any(p==pid or (scope=='cross' and (not fields.get(p) or fields[p]==field)) for p,_ in found):
                    raise ValueError('Vector backend violated candidate filters')
                exact = dict(expected)
                intersection = set(exact) & {p for p,_ in found}
                errors = [abs(score-exact[p]) for p,score in found if p in exact]
                rows.append({'query_id':pid,'scope':scope,'recall_at_20':len(intersection)/20,
                             'top1_match':found[0][0]==expected[0][0],
                             'max_shared_score_error':max(errors,default=0),'latency_ms':elapsed})
        result = {'server':version,'snapshot':snapshot,'protocol':'64 deterministic known-field stored vectors, self excluded, '
                  'all and cross-field scopes, 20 hits per query. Live approximate Qdrant vs exact NumPy cosine ranking. '
                  'Operational ANN parity, not research relevance. No duplicate grouping in the reference ranking.',
                  'summary':{scope:{'mean_recall_at_20':float(np.mean([r['recall_at_20'] for r in rows if r['scope']==scope])),
                                    'top1_match':float(np.mean([r['top1_match'] for r in rows if r['scope']==scope])),
                                    'p95_ms':float(np.percentile([r['latency_ms'] for r in rows if r['scope']==scope],95))}
                             for scope in ('all','cross')},'rows':rows}
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True);parser.add_argument('--collection',required=True)
    parser.add_argument('output',type=Path);args=parser.parse_args();evaluate(args.url,args.collection,args.output)
