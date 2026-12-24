"""Exercise the live provider through the real discovery API using a public synthetic prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
from time import perf_counter

from fastapi.testclient import TestClient

from app_v2 import load_app
from deepseek_review import credentials


def main(output: Path):
    if output.exists():
        raise FileExistsError(output)
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):
            del os.environ[name]
    key=secrets.token_hex(32)
    os.environ.update(DEEPSEEK_API_KEY=credentials(),RESEARCHLINKS_DEEPSEEK_MODEL='deepseek-v4-pro',
                      RESEARCHLINKS_DEEPSEEK_REASONING_EFFORT='none',
                      RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(key.encode()).hexdigest())
    payload={'problem':'Find mathematical methods for bounding the convergence time of randomized iterative algorithms in high-dimensional spaces.',
             'ranking':'llm','top_k':10}
    with TestClient(load_app(),headers={'Authorization':f'Bearer {key}'}) as client:
        models=client.get('/v1/models');models.raise_for_status()
        observed=[]
        for _ in range(2):
            start=perf_counter(); reply=client.post('/v1/discover',json=payload); elapsed=(perf_counter()-start)*1000
            reply.raise_for_status();body=reply.json();status=body['ranking']
            rows=body['results']
            if len(rows)!=10 or len({r['id'] for r in rows})!=10 or [r['final_rank'] for r in rows]!=list(range(1,11)):
                raise RuntimeError('Invalid API result')
            observed.append({'latency_ms':elapsed,'ranking':status,'ids':[row['id'] for row in rows]})
        report={'protocol':'One public synthetic research problem, authentic real BGE index and real DeepSeek Pro provider; repeat identical request to test cache. ASGI test client, no network deployment.',
                'models':models.json(),'observations':observed}
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as f:json.dump(report,f,indent=2)
        success=all(r['ranking']['applied']=='llm' for r in observed) and observed[1]['ranking']['cache_hit'] and observed[0]['ids']==observed[1]['ids']
        print(json.dumps({'successful':success,'observations':[{'latency_ms':r['latency_ms'],'ranking':r['ranking']} for r in observed]},indent=2))
        if not success:raise RuntimeError('Live provider smoke did not pass; report saved')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args();main(args.output)
