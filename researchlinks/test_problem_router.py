import pytest
from fastapi import HTTPException
from problem_router import create_router
from local_math_solver import create_local_solver


class Stub:
    def __init__(self,content):
        self.content=content
        self.calls=0

    def post(self,payload):
        self.calls+=1
        return {'model':'deepseek-flash','usage':{'prompt_tokens':100,'completion_tokens':20},
                'choices':[{'finish_reason':'stop','message':{'content':self.content}}]}


def test_translation_cache_and_interpretation_scope():
    provider=Stub('{"family":"minimum_assignment","costs":[[3,2],[2,9]]}')
    router=create_router(provider,create_local_solver())
    problem='Assign each worker to a unique job.'
    result=router(problem)
    assert result['verified'] and result['answer']['cost']==4
    assert result['verification_scope']=='interpreted_constraints'
    assert router(problem)['provider_calls']==0
    assert provider.calls==1


def test_rejects_unsupported_and_invalid_output():
    for value,code in [('{"unsupported":true}',422),('{"family":"reset","bound":4,"maps":[[0,1],[0,2]]}',502)]:
        with pytest.raises(HTTPException) as exc:
            create_router(Stub(value),create_local_solver())('A test problem')
        assert exc.value.status_code==code


def test_budget_prevents_call():
    provider=Stub('{}')
    with pytest.raises(HTTPException) as exc:
        create_router(provider,create_local_solver(),cap_micro=0)('A test problem')
    assert exc.value.status_code==429 and provider.calls==0


def test_explicit_costs_and_forbidden_pairs_override_copy_errors():
    provider=Stub('{"family":"minimum_assignment","costs":[[4,8],[2,9]]}')
    router=create_router(provider,create_local_solver())
    problem='Use one-based indices. Cost matrix: [[4,1],[2,9]]. Blocked assignments: [[1,2]].'
    result=router(problem)
    assert result['numeric_input_corrected']
    assert result['interpretation']['costs']==[[4,None],[2,9]]
    assert result['answer']['cost']==13
    with pytest.raises(HTTPException) as error:
        router(problem.replace('[1,2]','[0,2]'))
    assert error.value.status_code==422
