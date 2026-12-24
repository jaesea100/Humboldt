"""Exercise trusted solver downloads as executable programs on documented contest interfaces."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np

from app_v2 import create_app
from combinatorial_api_eval import oracle
from local_math_solver import create_local_solver

OUT=Path(__file__).resolve().parent/'data/supabase/contest_solver_v1'


def run():
    rng=random.Random(865867)
    cases=[{'family':'minimum_assignment','costs':[[17,8,16,9],[7,15,12,19],[6,9,10,11],[14,7,13,10]]},
           {'family':'maximum_flow','n':4,'source':0,'sink':3,'edges':[[0,1,3],[1,3,2],[0,2,4],[2,3,5],[3,0,3]]}]
    for n in (1,5,20,50,100,150,200):
        cases.append({'family':'minimum_assignment','costs':[[rng.randint(1,1000) for _ in range(n)] for _ in range(n)]})
    for n in (2,5,20,50,100,250,500):
        edges=[[rng.randrange(n),rng.randrange(n),rng.randint(1,10**9)] for _ in range(1000)]
        cases.append({'family':'maximum_flow','n':n,'source':0,'sink':n-1,'edges':edges})
    OUT.mkdir(exist_ok=True)
    with (OUT/'plan.json').open('x') as f:json.dump({'cases':cases,'seed':865867,'sources':['https://cses.fi/problemset/task/2129','https://cses.fi/problemset/task/1694'],'protocol':'Use the two published examples followed by seven synthetic tasks per interface. Check all objectives and assignment witnesses against independent oracles. No external judge submission.'},f)
    app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},
                   {'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,
                   api_key_hashes=[hashlib.sha256(b'local-eval').hexdigest()],local_solver=create_local_solver())
    rows=[]
    with TestClient(app,headers={'Authorization':'Bearer local-eval'}) as client,tempfile.TemporaryDirectory() as tmp:
        modules={}
        for family in ('minimum_assignment','maximum_flow'):
            response=client.get('/v1/research/solve/local/implementation/'+family,params={'interface':'stdio'})
            response.raise_for_status()
            modules[family]=Path(tmp)/(family+'.py')
            modules[family].write_bytes(response.content)
        for i,task in enumerate(cases):
            family=task['family'];assignment=family=='minimum_assignment'
            if assignment:
                matrix=task['costs'];n=len(matrix)
                text=str(n)+'\n'+'\n'.join(' '.join(map(str,row)) for row in matrix)+'\n'
            else:
                n=task['n'];edges=task['edges']
                text=f'{n} {len(edges)}\n'+'\n'.join(f'{a+1} {b+1} {cap}' for a,b,cap in edges)+'\n'
            start=perf_counter()
            result=subprocess.run([sys.executable,'-I','-S',str(modules[family])],input=text,text=True,capture_output=True,check=True,timeout=5)
            elapsed=perf_counter()-start
            lines=result.stdout.splitlines();value=int(lines[0]);expected=oracle(task)
            if assignment:
                pairs=[tuple(map(int,s.split())) for s in lines[1:]]
                assert len(pairs)==n and sorted(a for a,b in pairs)==sorted(b for a,b in pairs)==list(range(1,n+1))
                assert sum(matrix[a-1][b-1] for a,b in pairs)==value
            else:assert len(lines)==1
            rows.append({'case':i,'family':family,'n':n,'expected':expected,'actual':value,'correct':value==expected,'seconds':elapsed})
        assert [r['actual'] for r in rows[:2]]==[33,6]
        assert all(r['correct'] for r in rows)
        report={'count':len(rows),'correct':sum(r['correct'] for r in rows),'max_seconds':max(r['seconds'] for r in rows),'rows':rows,'provider_calls':0}
        with (OUT/'results.json').open('x') as f:json.dump(report,f,indent=2)
        print({k:v for k,v in report.items() if k!='rows'})


if __name__=='__main__':run()
