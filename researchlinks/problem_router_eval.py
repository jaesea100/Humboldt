"""Paired prose-to-solver test. No expected answers are sent to the provider."""
import json
from pathlib import Path
import random
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from app_v2 import create_app
from combinatorial_api_eval import oracle
from deepseek_review import authorize
from deepseek_transport import DeepSeekTransport
from larger_solver_holdout import valid
from local_math_solver import create_local_solver, LocalSolveRequest
from problem_router import create_router, MODEL

OUT=Path(__file__).resolve().parent/'data/supabase/problem_router_v1'


def cases():
    rng=random.Random(765483)
    rows=[]
    def add(t,problem):
        rows.append({'task':t,'problem':problem})
    for i in range(3):
        n=8+i*2
        costs=[[rng.randint(-40,99) for _ in range(n+1)] for _ in range(n)]
        add({'family':'minimum_assignment','costs':costs},f'Each of {n} workers needs a different job. One job can remain unused. The rows below give the cost of assigning each worker to each job. Find the minimum total cost.\n'+ '\n'.join(' '.join(map(str,r)) for r in costs))
        edges=[[a,b,rng.randint(1,90)] for a,b in (rng.sample(range(n),2) for _ in range(3*n))]
        add({'family':'maximum_flow','n':n,'source':0,'sink':n-1,'edges':edges},f'Find the maximum flow from node 0 to node {n-1} in a directed network with {n} nodes numbered from zero. Each triple gives tail, head, capacity. Parallel arcs count separately. {edges}')
        marks=[0,1,4,9,15,22,32,34]
        anchors=sorted(rng.sample(marks[1:-1],2))
        add({'family':'ruler','size':8,'bound':34,'anchors':anchors},f'Place eight marks on an integer ruler, starting at zero and ending no later than 34. Include {anchors}. Every positive pairwise distance must occur once at most. Give the increasing marks.')
        k=36+i*2
        add({'family':'schur','n':k,'a':1},f'Color 1 through {k} using four colors numbered 0 to 3. No x+y=z may have all three numbers the same color, even when x=y. Return the colors in numerical order.')
        maps=[list(range(1,n))+[0],[0]+list(range(1,n-1))+[0]]
        bound=(n-1)**2
        if bound>64:
            maps[1]=[0 if x%2==0 else 1 for x in range(n)]
            bound=12
        add({'family':'reset','maps':maps,'bound':bound},f'Find a binary word of at most {bound} symbols that sends all states to one state. The binary automaton has {n} states numbered 0 to {n-1}. The successor tables for symbols 0 and 1 respectively are {maps[0]} and {maps[1]}. Apply the word left to right.')
        perm=rng.sample(range(n),n)
        edges=[[perm[a],perm[b]] for a in range(n) for b in range(a+1,min(n,a+3))]
        add({'family':'bandwidth','n':n,'bound':2,'edges':edges},f'Arrange vertices 0 through {n-1} of an undirected graph in a line, with each edge spanning at most two positions. Give the vertex order. Edges: {edges}')
    return rows


def score(t,answer):
    family=t['family']
    if family in ('minimum_assignment','maximum_flow'):
        return type(answer) is int and answer==oracle(t)
    return valid({'family':family,'params':{k:v for k,v in t.items() if k!='family'}},answer)


def run():
    OUT.mkdir(exist_ok=True)
    rows=cases()
    with (OUT/'plan.json').open('x') as f:json.dump({'cases':rows,'protocol':'18 frozen prose tasks, three per supported family. One non-thinking Flash call per arm. Compare direct answer vs translation plus verified local solving. Require correct interpretation as well as independently checked answer. Count unsupported or malformed responses as failures. No retries.'},f,indent=2)
    local=create_local_solver()
    with httpx.Client(auth=authorize,timeout=60,trust_env=False) as provider:
        transport=DeepSeekTransport(provider)
        app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},
                       {'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,
                       api_key_hashes=[sha256(b'local-eval').hexdigest()],local_solver=local,
                       problem_router=create_router(transport,local))
        with TestClient(app,headers={'Authorization':'Bearer local-eval'}) as client:
            def solve(item):
                i,row=item
                t=row['task'];problem=row['problem']
                r=client.post('/v1/research/solve/problem',json={'problem':problem})
                output=r.json()
                expected=TypeAdapter(LocalSolveRequest).validate_python(t).model_dump(mode='json')
                interpreted=output.get('interpretation')==expected
                answer=output.get('answer')
                if isinstance(answer,dict):answer=answer.get('cost',answer.get('value'))
                return {'id':i,'family':t['family'],'interpreted':interpreted,'correct':interpreted and score(t,answer),'response':output}
            with ThreadPoolExecutor(2) as pool:results=list(pool.map(solve,enumerate(rows)))
            with (OUT/'router.json').open('x') as f:json.dump(results,f,indent=2)
            print('Router',sum(r['correct'] for r in results),flush=True)
            def direct(item):
                i,row=item
                payload={'model':MODEL,'max_tokens':1024,'thinking':{'type':'disabled'},'response_format':{'type':'json_object'},'messages':[{'role':'system','content':'Solve the problem directly. Return only JSON {"answer": integer} for an objective or {"answer":[integers]} for a construction.'},{'role':'user','content':row['problem']}]}
                data=transport.post(payload);choice=data['choices'][0];u=data['usage']
                answer=None
                if choice['finish_reason']=='stop' and data['model']==MODEL:
                    try:answer=json.loads(choice['message']['content'])['answer']
                    except (ValueError,TypeError,KeyError):pass
                return {'id':i,'answer':answer,'correct':score(row['task'],answer),'cost_micro':(300*u['prompt_tokens']+1200*u['completion_tokens']+999)//1000}
            with ThreadPoolExecutor(3) as pool:baseline=list(pool.map(direct,enumerate(rows)))
    report={'count':len(rows),'direct':sum(r['correct'] for r in baseline),'routed':sum(r['correct'] for r in results),'interpretations':sum(r['interpreted'] for r in results),'estimated_peak_usd':(sum(r['cost_micro'] for r in baseline)+sum(r['response'].get('estimated_peak_micro_usd',0) for r in results))/1e6,'baseline':baseline,'router':results}
    with (OUT/'results.json').open('x') as f:json.dump(report,f,indent=2)
    print({k:v for k,v in report.items() if k not in ('baseline','router')})


if __name__=='__main__':run()
