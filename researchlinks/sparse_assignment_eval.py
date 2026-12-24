"""Paired translation test for forbidden assignments with independent optimum checks."""
from pathlib import Path
import json,random,sys
from hashlib import sha256
import numpy as np
from scipy.optimize import linear_sum_assignment
from fastapi.testclient import TestClient
import httpx
from app_v2 import create_app
from deepseek_review import authorize
from deepseek_transport import DeepSeekTransport
from local_math_solver import create_local_solver
from problem_router import create_router

OUT=Path(__file__).resolve().parent/'data/supabase/sparse_assignment_v1'

def cases(fresh=False):
    rng=random.Random(38439 if fresh else 2473)
    rows=[]
    for i in range(12):
        n=4+i%4
        m=n+1
        costs=[[rng.randint(-20,30) for _ in range(m)] for _ in range(n)]
        blocked=[(a,b) for a in range(n) for b in range(m) if b!=a and rng.random()<.25]
        if i%4==0:
            blocked=[(a,b) for a in (0,1) for b in range(1,m)]
        masked=[[None if (a,b) in blocked else c for b,c in enumerate(row)] for a,row in enumerate(costs)]
        problem=f'Assign every worker to a distinct job at minimum cost. Workers and jobs are numbered from zero. Costs by worker are {costs}. These worker-job pairs are forbidden: {blocked}. If impossible, establish infeasibility.'
        if fresh:
            offset=i%2
            labels='one-based' if offset else 'zero-based'
            pairs=[[a+offset,b+offset] for a,b in blocked]
            problem=f'Minimize total staffing cost, using one unique position per employee. Use {labels} indices. Cost matrix: {costs}. Blocked assignments: {pairs}. Prove infeasibility if necessary.'
        rows.append({'problem':problem,'masked':masked})
    return rows

def oracle(costs):
    matrix=np.array([[np.inf if c is None else c for c in row] for row in costs])
    try:
        i,j=linear_sum_assignment(matrix)
        return int(matrix[i,j].sum())
    except ValueError:return None

def run(stage):
    OUT.mkdir(exist_ok=True)
    plan=OUT/('fresh_plan.json' if stage=='fresh' else 'plan.json')
    if stage in ('before','fresh'):
        with plan.open('x') as f:json.dump({'cases':cases(stage=='fresh'),'protocol':'12 fixed prose instances. Compare previous and extended router on identical inputs; exact mask and optimum or certified infeasibility required. Keep all failures. No retries.'},f,indent=2)
    rows=json.loads(plan.read_text())['cases']
    solver=create_local_solver()
    results=[]
    with httpx.Client(auth=authorize,timeout=45,trust_env=False) as http:
        router=create_router(DeepSeekTransport(http),solver,cap_micro=30000)
        app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},{'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,api_key_hashes=[sha256(b'eval').hexdigest()],local_solver=solver,problem_router=router)
        with TestClient(app,headers={'Authorization':'Bearer eval'}) as client:
            for i,row in enumerate(rows):
                r=client.post('/v1/research/solve/problem',json={'problem':row['problem']})
                body=r.json()
                expected=oracle(row['masked'])
                exact=body.get('interpretation',{}).get('costs')==row['masked']
                correct=exact and body.get('verified') and (body['status']=='infeasible' if expected is None else (body.get('answer') or {}).get('cost')==expected)
                results.append({'id':i,'http':r.status_code,'expected':expected,'exact':exact,'correct':bool(correct),'response':body})
                print(i,r.status_code,exact,correct,flush=True)
                if r.status_code==503:raise RuntimeError('Provider unavailable')
    with (OUT/(stage+'.json')).open('x') as f:json.dump(results,f,indent=2)
    print('Correct',sum(r['correct'] for r in results))
if __name__=='__main__':run(sys.argv[1])
