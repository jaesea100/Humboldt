"""Check both authenticated Python downloads on fresh instances in an isolated interpreter."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from fastapi.testclient import TestClient
import numpy as np

from app_v2 import create_app
from combinatorial_api_eval import oracle
from local_math_solver import create_local_solver

OUT=Path(__file__).resolve().parent/'data/supabase/solver_exports_v1'


def run():
    rng=random.Random(861227)
    cases=[]
    for i in range(40):
        n=2+i%15;m=n+rng.randrange(5)
        cases.append({'family':'minimum_assignment','costs':[[rng.randrange(-500,501) for _ in range(m)] for _ in range(n)]})
        edges=[[*rng.sample(range(n),2),rng.randrange(100)] for _ in range(n*4)]
        cases.append({'family':'maximum_flow','n':n,'source':1,'sink':0,'edges':edges})
    OUT.mkdir(exist_ok=True)
    with (OUT/'plan.json').open('x') as f:json.dump({'seed':861227,'cases':cases},f,indent=2)
    app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},
                   {'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,
                   api_key_hashes=[hashlib.sha256(b'local-eval').hexdigest()],local_solver=create_local_solver())
    with TestClient(app) as client,tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        hashes={}
        for family in ('minimum_assignment','maximum_flow'):
            path='/v1/research/solve/local/implementation/'+family
            assert client.get(path).status_code==401
            r=client.get(path,headers={'Authorization':'Bearer local-eval'})
            r.raise_for_status()
            (directory/(family+'.py')).write_bytes(r.content)
            hashes[family]=hashlib.sha256(r.content).hexdigest()
        runner='''import json,sys
from minimum_assignment import minimum_assignment,verify_assignment
from maximum_flow import maximum_flow,verify_flow
out=[]
for task in json.load(sys.stdin):
    if task['family']=='minimum_assignment':
        result=minimum_assignment(task['costs'])
        assert verify_assignment(task['costs'],result)
        out.append(result['cost'])
    else:
        args=(task['n'],task['edges'],task['source'],task['sink'])
        result=maximum_flow(*args)
        assert verify_flow(*args,result)
        out.append(result['value'])
print(json.dumps(out))
'''
        # The only modules executed here are generated from the two trusted local functions.
        response=subprocess.run([sys.executable,'-E','-S','-c',runner],cwd=directory,input=json.dumps(cases),
                                text=True,capture_output=True,check=True,timeout=30)
        actual=json.loads(response.stdout)
    expected=[oracle(task) for task in cases]
    matches=[a==b for a,b in zip(actual,expected,strict=True)]
    report={'count':len(cases),'correct':sum(matches),'source_hashes':hashes,'provider_calls':0,'expected':expected,'actual':actual}
    with (OUT/'results.json').open('x') as f:json.dump(report,f,indent=2)
    print('Standalone Python downloads:',sum(matches),'of',len(cases),'matched independent objective values.')
    assert all(matches)


if __name__=='__main__':run()
