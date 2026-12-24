"""Controlled synthetic vector capacity test; not scientific relevance evidence."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep

import httpx
import numpy as np

from app_v2 import CORPUS_PATH, INDEX_PATH, RAW
from fresh_index import load_index
from qdrant_sync import publish
from retrieval import QdrantBackend


def evaluate(url, collection, output, count=100_000):
    if output.exists():
        raise FileExistsError(output)
    original_ids, source_vectors, source_meta = load_index(INDEX_PATH, CORPUS_PATH)
    fields = json.loads((RAW/'humboldt_crossfield_labels.json').read_text())['fields']
    if count < len(original_ids):
        raise ValueError('Capacity corpus must include at least the original snapshot')
    rng = np.random.default_rng(20261224)
    vectors = np.empty((count,1024),dtype=np.float32)
    vectors[:len(original_ids)] = source_vectors
    ids = list(original_ids)
    for start in range(len(ids),count,512):
        length = min(512,count-start)
        source = rng.integers(len(original_ids),size=length)
        noise = rng.standard_normal((length,1024),dtype=np.float32) * (0.25/np.sqrt(1024))
        perturbed = source_vectors[source]+noise
        vectors[start:start+length] = perturbed / np.linalg.norm(perturbed,axis=1,keepdims=True)
        for j, origin in enumerate(source):
            pid = f'synthetic-capacity-{start+j:07d}'
            ids.append(pid)
            fields[pid] = fields.get(original_ids[origin])
    meta = {'revision':'synthetic-capacity-v1', 'source_sha256':hashlib.sha256(json.dumps({
        'source_sha256':source_meta['source_sha256'],'count':count,'seed':20261224,'noise_scale':0.25},sort_keys=True).encode()).hexdigest()}
    with httpx.Client(timeout=120,limits=httpx.Limits(max_connections=32,max_keepalive_connections=16)) as client:
        server=client.get(url).json()
        start=perf_counter(); snapshot=publish(url,collection,client,ids,vectors,meta,fields,batch_size=256)
        publish_seconds=perf_counter()-start
        collection_url=f'{url.rstrip("/")}/collections/{collection}'
        deadline=perf_counter()+300
        while True:
            response=client.get(collection_url); response.raise_for_status(); info=response.json()['result']
            if info['status']=='green' and info['indexed_vectors_count']>=0.9*count:
                break
            if perf_counter()>deadline:
                raise RuntimeError('Index did not become ready')
            sleep(2)
        print(f'Collection indexed {info["indexed_vectors_count"]}/{count}',flush=True)
        backend=QdrantBackend(url,collection,meta['revision'],ids,source_sha256=meta['source_sha256'],client=client)
        known=[i for i,pid in enumerate(original_ids) if fields.get(pid)]
        chosen=rng.choice(known,size=64,replace=False)
        field_values=np.asarray([fields.get(pid) or '' for pid in ids])
        cases=[]
        for i in chosen:
            scores=vectors@vectors[i]
            for scope in ('all','cross'):
                field=fields[original_ids[i]] if scope=='cross' else None
                eligible=np.ones(count,dtype=bool) if scope=='all' else ((field_values!='')&(field_values!=field))
                eligible[i]=False
                candidates=np.flatnonzero(eligible)
                candidates=candidates[np.argpartition(-scores[candidates],19)[:20]]
                expected=sorted(candidates,key=lambda j:(-float(scores[j]),ids[j]))
                cases.append((i,scope,field,[ids[j] for j in expected]))
        def search(case):
            i,scope,field,expected=case
            started=perf_counter(); found=backend.query(vectors[i],scope,field,[ids[i]],limit=20)
            latency=(perf_counter()-started)*1000
            returned=[pid for pid,_ in found]
            if len(returned)!=20 or ids[i] in returned or (scope=='cross' and any(not fields.get(p) or fields[p]==field for p in returned)):
                raise RuntimeError('Invalid filtered result')
            return {'scope':scope,'query_id':ids[i],'recall_at_20':len(set(expected)&set(returned))/20,
                    'top1_match':expected[0]==returned[0],'latency_ms':latency}
        stages=[]
        for concurrency in (1,8,16):
            started=perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows=list(pool.map(search,cases))
            duration=perf_counter()-started
            stage={'concurrency':concurrency,'requests':len(rows),'throughput_rps':len(rows)/duration,
                   'summary':{scope:{'mean_recall_at_20':float(np.mean([r['recall_at_20'] for r in rows if r['scope']==scope])),
                                     'top1_match':float(np.mean([r['top1_match'] for r in rows if r['scope']==scope])),
                                     'p95_ms':float(np.percentile([r['latency_ms'] for r in rows if r['scope']==scope],95))}
                              for scope in ('all','cross')},'rows':rows}
            stages.append(stage);print(json.dumps({k:v for k,v in stage.items() if k!='rows'}),flush=True)
        result={'server':server,'snapshot':snapshot,'protocol':'Real snapshot with synthetic normalized perturbations of randomly selected vectors; '
                'controlled capacity test only. Same 64 seeded source queries in unrestricted and cross-field modes, excluding the original source. '
                'Exact cosine top20 reference; 1/8/16 concurrent clients.',
                'real_count':len(original_ids),'synthetic_count':count-len(original_ids),'publish_seconds':publish_seconds,
                'index_state':{k:info[k] for k in ('status','optimizer_status','points_count','indexed_vectors_count','segments_count')},'stages':stages}
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as f:json.dump(result,f,indent=2)
        print(f'Capacity report saved to {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True);parser.add_argument('--collection',required=True);parser.add_argument('--count',type=int,default=100000)
    parser.add_argument('output',type=Path);args=parser.parse_args();evaluate(args.url,args.collection,args.output,args.count)
