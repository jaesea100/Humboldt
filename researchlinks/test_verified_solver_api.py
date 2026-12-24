from fastapi.testclient import TestClient

from verified_solver_api import create_solver_api, verified_result


TASK={'family':'ruler','id':'sample','params':{'size':3,'bound':4,'anchors':[1]}}
CERTIFICATE=[0,1,3]
TRACE=[{'tool':'search_certificate','result':{'status':'found','answer':CERTIFICATE}}]


def test_fallback_revalidates_and_prefers_correct_final_answer():
    assert verified_result(TASK,CERTIFICATE,TRACE)['answer_source']=='model'
    assert verified_result(TASK,None,TRACE)=={'answer':CERTIFICATE,'solved':True,'answer_source':'verified_tool_fallback'}
    assert not verified_result(TASK,None,[{'tool':'search_certificate','result':{'status':'found','answer':[0,1,2]}}])['solved']


def test_api_returns_verified_result_and_replays_without_provider_call():
    calls=[]
    def fake(row,arm):
        calls.append(arm)
        return {'answer':None,'finish':'JSONDecodeError','trace':TRACE}
    with TestClient(create_solver_api([{'task':TASK}],fake,'secret')) as client:
        url='/v1/research/solve';payload={'task_id':'sample','context':'baseline'}
        assert client.post(url,json=payload).status_code==401
        headers={'Authorization':'Bearer secret'}
        response=client.post(url,json=payload,headers=headers)
        assert response.json()['answer_source']=='verified_tool_fallback'
        assert client.post(url,json=payload,headers=headers).json()==response.json()
        assert calls==['baseline']
