"""Authenticated API for an explicitly configured set of bounded solver tasks."""
from hmac import compare_digest
from threading import Lock
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from larger_solver_holdout import valid


class SolveRequest(BaseModel):
    task_id: str
    context: Literal['baseline', 'humboldt']


def verified_result(task, model_answer, trace):
    if valid(task, model_answer):
        return {'answer': model_answer, 'solved': True, 'answer_source': 'model'}
    for entry in reversed(trace):
        result=entry['result']
        candidate=None
        if entry['tool']=='search_certificate' and result.get('status')=='found':
            candidate=result.get('answer')
        elif entry['tool']=='check_answer' and result.get('status')=='checked' and result.get('valid') is True:
            candidate=(entry.get('arguments') or {}).get('answer')
        if valid(task,candidate):
            return {'answer':candidate,'solved':True,'answer_source':'verified_tool_fallback'}
    return {'answer':None,'solved':False,'answer_source':None}


def create_solver_api(rows, solve, token):
    if not token:raise ValueError('Solver API requires a bearer token')
    app=FastAPI(title='Humboldt verified solver pilot')
    tasks={row['task']['id']:row for row in rows}
    cache={}
    locks={(tid,context):Lock() for tid in tasks for context in ('baseline','humboldt')}

    @app.post('/v1/research/solve')
    def run(request: SolveRequest, authorization: str = Header(default='')):
        if not compare_digest(authorization.encode(),('Bearer '+token).encode()):
            raise HTTPException(401,'Invalid bearer token')
        if request.task_id not in tasks:raise HTTPException(404,'Task is outside the configured solver pilot')
        key=(request.task_id,request.context)
        with locks[key]:
            if key not in cache:
                row=tasks[request.task_id]
                response=solve(row,request.context)
                cache[key]=response|verified_result(row['task'],response['answer'],response['trace'])
            return cache[key]

    return app
