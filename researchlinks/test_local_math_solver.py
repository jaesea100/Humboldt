from hashlib import sha256

import numpy as np
from fastapi.testclient import TestClient

from app_v2 import create_app
from improved_local_search import merge_reset_word
from local_math_solver import create_local_solver


def client(search):
    token='test-key'
    app=create_app(['a'],np.array([[1]],dtype=np.float32),{'max_seq_length':512},
                   {'a':{'abstract':'sample','title':'sample'}},{'a':'math'},None,
                   api_key_hashes=[sha256(token.encode()).hexdigest()],local_solver=create_local_solver(search))
    return TestClient(app),{'Authorization':'Bearer '+token}


def test_local_solver_checks_auth_input_and_candidate_without_paid_provider():
    calls=[]
    def search(task,prefix,order):
        calls.append(task)
        return {'status':'found','answer':[0,1,3],'engine':'fixture'}
    c,auth=client(search)
    url='/v1/research/solve/local'
    task={'family':'ruler','size':3,'bound':4,'anchors':[1]}
    assert c.post(url,json=task).status_code==401
    assert c.post(url,json=task|{'anchors':[6]},headers=auth).status_code==422
    result=c.post(url,json=task,headers=auth)
    assert result.status_code==200
    assert result.json()['verified'] and result.json()['provider_calls']==0
    assert result.json()['answer']==[0,1,3] and len(calls)==1
    bad,_=client(lambda *_:{'status':'found','answer':[0,1,2]})
    assert bad.post(url,json=task,headers=auth).status_code==503


def test_pair_merging_respects_bound_and_handles_unmergeable_pairs():
    assert merge_reset_word([[1,2,0],[0,1,0]],[0,1,2],3) is None
    word=merge_reset_word([[1,2,0],[0,1,0]],[0,1,2],4)
    assert word is not None
    states={0,1,2}
    for symbol in word:
        states={[[1,2,0],[0,1,0]][symbol][i] for i in states}
    assert len(states)==1
    assert merge_reset_word([[1,0],[0,1]],[0,1],8) is None


def test_certified_optimization_supports_negative_costs_parallel_arcs_and_rejects_invalid_inputs():
    c,auth=client(None)
    url='/v1/research/solve/local'
    assignment={'family':'minimum_assignment','costs':[[-4,1,2],[-3,4,1]]}
    flow={'family':'maximum_flow','n':3,'source':0,'sink':2,'edges':[[0,1,2],[0,1,3],[1,2,4],[1,0,1]]}
    for task,field,value in ((assignment,'cost',-3),(flow,'value',4)):
        response=c.post(url,json=task,headers=auth)
        assert response.status_code==200 and response.json()['verified']
        assert response.json()['answer'][field]==value
        assert response.json()['provider_calls']==0
    for task in (assignment|{'costs':[[1,2],[1]]},flow|{'source':2},flow|{'edges':[[0,1,-1]]}):
        assert c.post(url,json=task,headers=auth).status_code==422


def test_certificates_reject_wrong_objectives_and_infeasible_witnesses():
    from verified_combinatorial import minimum_assignment, maximum_flow, verify_assignment, verify_flow
    costs=[[3,4],[4,8]]
    assignment=minimum_assignment(costs)
    assert verify_assignment(costs,assignment)
    assert not verify_assignment(costs,assignment|{'assignment':[1,1]})
    assert not verify_assignment(costs,assignment|{'cost':0})
    args=(3,[(0,1,3),(1,2,2)],0,2)
    flow=maximum_flow(*args)
    assert verify_flow(*args,flow)
    assert not verify_flow(*args,flow|{'source_cut':[0]})
    assert not verify_flow(*args,flow|{'edge_flows':[3,2]})


def test_reset_impossibility_certificate_and_prefix():
    from local_math_solver import verify_reset_obstruction
    c, auth = client(__import__('improved_local_search').search_improved)
    task = {'family':'reset','maps':[[1,0],[0,1]],'bound':8}
    r = c.post('/v1/research/solve/local',json=task,headers=auth).json()
    assert r['verified'] and r['status']=='infeasible' and r['answer'] is None
    assert verify_reset_obstruction(task['maps'],[],r['certificate'])
    assert not verify_reset_obstruction([[1,0],[0,0]],[],r['certificate'])


def test_sparse_assignment_verifies_optimum_and_deficient_rows():
    from verified_combinatorial import verify_assignment
    c,auth=client(None)
    url='/v1/research/solve/local'
    costs=[[None,-4,3],[1,None,5],[2,0,None]]
    result=c.post(url,json={'family':'minimum_assignment','costs':costs},headers=auth).json()
    assert result['verified'] and result['answer']['cost']==3
    assert not verify_assignment(costs,result['answer']|{'assignment':[0,1,2]})
    impossible=[[5,None,None],[0,None,None],[None,1,2]]
    result=c.post(url,json={'family':'minimum_assignment','costs':impossible},headers=auth).json()
    assert result['status']=='infeasible' and result['verified']
    assert verify_assignment(impossible,result['certificate'])
    assert not verify_assignment(impossible,result['certificate']|{'neighbor_columns':[]})


def test_lean_impossibility_proof_is_bound_to_request():
    import hashlib
    from proofs.obstruction import LEAN
    import pytest
    if not LEAN.exists():
        pytest.skip('Lean toolchain not installed')
    c,auth=client(__import__('improved_local_search').search_improved)
    url='/v1/research/solve/local?lean=true'
    for task in ({'family':'reset','maps':[[1,0],[0,1]],'bound':8},
                 {'family':'minimum_assignment','costs':[[None,10],[None,3]]}):
        result=c.post(url,json=task,headers=auth)
        assert result.status_code==200
        body=result.json()
        proof=body['lean_proof']
        assert body['status']=='infeasible'
        assert '¬ ∃' in proof['source']
        assert hashlib.sha256(proof['source'].encode()).hexdigest()==proof['sha256']
    solved=c.post(url,json={'family':'minimum_assignment','costs':[[2,3],[4,1]]},headers=auth)
    assert 'lean_proof' not in solved.json()
