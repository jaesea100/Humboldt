"""Freeze and validate a fresh, independently scored API benchmark for assignment and flow."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from fastapi.testclient import TestClient
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from app_v2 import create_app
from local_math_solver import create_local_solver

OUT=Path(__file__).resolve().parent/'data/supabase/combinatorial_api_v1'
SEED=8170331


def problems():
    rng=random.Random(SEED)
    cases=[]
    for i in range(32):
        n=(1,4,8,13,24,40,75,128)[i%8]
        m=min(128,n+(i%5)*3)
        costs=[[rng.randrange(-1000,1001) for _ in range(m)] for _ in range(n)]
        if i%4==0:costs=[[x%7 for x in row] for row in costs]
        cases.append({'family':'minimum_assignment','costs':costs})
    for i in range(32):
        n=(2,5,9,16,32,64,100,200)[i%8]
        edges=[]
        for _ in range(min(5000,n*(3+i%6))):
            x,y=rng.sample(range(n),2)
            if i%4==0 and (x==0 or y==n-1):continue
            edges.append([x,y,rng.randrange(0,1000000001)])
        cases.append({'family':'maximum_flow','n':n,'source':0,'sink':n-1,'edges':edges})
    return cases


def oracle(task):
    if task['family']=='minimum_assignment':
        matrix=np.array(task['costs'],dtype=np.int64)
        row,col=linear_sum_assignment(matrix)
        return int(matrix[row,col].sum())
    graph=nx.DiGraph()
    graph.add_nodes_from(range(task['n']))
    for u,v,cap in task['edges']:
        graph.add_edge(u,v,capacity=cap+graph.get_edge_data(u,v,{}).get('capacity',0))
    return nx.maximum_flow_value(graph,task['source'],task['sink'],flow_func=nx.algorithms.flow.preflow_push)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    cases=problems()
    plan=OUT/'plan.json'
    with plan.open('x') as f:
        json.dump({'seed':SEED,'cases':cases,'protocol':'All 64 preselected tasks, 32 each assignment and flow. Include rectangular, negative-cost, tied, disconnected and parallel arc examples. Compare authenticated local API results with independent SciPy and NetworkX optima. No model calls. Report API latency excluding oracle.'},f)
    app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},
                   {'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,
                   api_key_hashes=[sha256(b'local-eval').hexdigest()],local_solver=create_local_solver())
    rows=[]
    with TestClient(app,headers={'Authorization':'Bearer local-eval'}) as client:
        for i,task in enumerate(cases):
            expected=oracle(task)
            start=perf_counter()
            response=client.post('/v1/research/solve/local',json=task)
            ms=(perf_counter()-start)*1000
            response.raise_for_status()
            result=response.json()
            assert result['verified'] and result['provider_calls']==0
            value=result['answer']['cost' if task['family']=='minimum_assignment' else 'value']
            rows.append({'id':i,'family':task['family'],'expected':expected,'actual':value,
                         'match':value==expected,'api_ms':ms,'response':result})
    summary={family:{'count':len(group),'correct':sum(r['match'] for r in group),
                     'median_ms':float(np.median([r['api_ms'] for r in group])),
                     'p95_ms':float(np.percentile([r['api_ms'] for r in group],95))}
             for family in sorted(set(r['family'] for r in rows))
             for group in [[r for r in rows if r['family']==family]]}
    with (OUT/'results.json').open('x') as f:
        json.dump({'plan_sha256':sha256(plan.read_bytes()).hexdigest(),'summary':summary,'rows':rows,'provider_calls':0},f,indent=2)
    print(json.dumps(summary,indent=2))
    assert all(r['match'] for r in rows)


if __name__=='__main__':run()
