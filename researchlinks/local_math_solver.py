"""Validated request models and verified output for the bounded local solver API."""
from threading import BoundedSemaphore
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from improved_local_search import search_improved
from larger_solver_holdout import valid
from verified_combinatorial import maximum_flow, minimum_assignment, verify_assignment, verify_flow

Mark=Annotated[int,Field(ge=0,le=511,strict=True)]
Vertex=Annotated[int,Field(ge=0,le=47,strict=True)]
Color=Annotated[int,Field(ge=0,le=3,strict=True)]
Symbol=Annotated[int,Field(ge=0,le=1,strict=True)]


class TaskRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    order: Literal['ascending','descending','constrained_first']='constrained_first'


class RulerRequest(TaskRequest):
    family: Literal['ruler']
    size: int=Field(ge=2,le=24,strict=True)
    bound: int=Field(ge=1,le=511,strict=True)
    anchors: list[Mark]=Field(default_factory=list,max_length=23)
    prefix: list[Mark]=Field(default_factory=list,max_length=24)

    @model_validator(mode='after')
    def check_marks(self):
        if self.anchors!=list(dict.fromkeys(self.anchors)) or any(x>self.bound for x in self.anchors+self.prefix):
            raise ValueError('Anchors must be distinct and all marks must lie within the ruler bound')
        if len(set(self.anchors)|{0})>self.size or len(self.prefix)>self.size:
            raise ValueError('Too many marks for the requested ruler')
        return self


class SchurRequest(TaskRequest):
    family: Literal['schur']
    n: int=Field(ge=1,le=64,strict=True)
    a: int=Field(default=1,ge=1,le=8,strict=True)
    prefix: list[Color]=Field(default_factory=list,max_length=64)

    @model_validator(mode='after')
    def check_prefix(self):
        if len(self.prefix)>self.n:raise ValueError('Prefix has more colors than points')
        return self


class ResetRequest(TaskRequest):
    family: Literal['reset']
    bound: int=Field(ge=1,le=64,strict=True)
    maps: tuple[list[Vertex],list[Vertex]]
    prefix: list[Symbol]=Field(default_factory=list,max_length=64)

    @model_validator(mode='after')
    def check_automaton(self):
        n=len(self.maps[0])
        if not 2<=n<=24 or len(self.maps[1])!=n or any(x>=n for row in self.maps for x in row):
            raise ValueError('Both transition tables must cover the same 2–24 states')
        if len(self.prefix)>self.bound:raise ValueError('Prefix exceeds the word length bound')
        return self


class BandwidthRequest(TaskRequest):
    family: Literal['bandwidth']
    n: int=Field(ge=2,le=48,strict=True)
    bound: int=Field(ge=1,le=47,strict=True)
    edges: list[tuple[Vertex,Vertex]]=Field(min_length=1,max_length=1128)
    prefix: list[Vertex]=Field(default_factory=list,max_length=48)

    @model_validator(mode='after')
    def check_graph(self):
        if any(a==b or max(a,b)>=self.n for a,b in self.edges):
            raise ValueError('Edges must connect distinct in-range vertices')
        if len(self.prefix)>self.n or any(x>=self.n for x in self.prefix):
            raise ValueError('Prefix contains an out-of-range vertex or exceeds the graph size')
        return self


Cost=Annotated[int,Field(ge=-1_000_000_000,le=1_000_000_000,strict=True)]
Capacity=Annotated[int,Field(ge=0,le=1_000_000_000,strict=True)]
FlowVertex=Annotated[int,Field(ge=0,le=499,strict=True)]
CostRow=Annotated[list[Cost|None],Field(min_length=1,max_length=200)]


class AssignmentRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    family: Literal['minimum_assignment']
    costs: list[CostRow]=Field(min_length=1,max_length=200)

    @model_validator(mode='after')
    def check_matrix(self):
        width=len(self.costs[0])
        if len(self.costs)>width or any(len(row)!=width for row in self.costs):
            raise ValueError('Cost matrix must be rectangular with at least as many columns as rows')
        return self


class MaxFlowRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    family: Literal['maximum_flow']
    n: int=Field(ge=2,le=500,strict=True)
    source: FlowVertex
    sink: FlowVertex
    edges: list[tuple[FlowVertex,FlowVertex,Capacity]]=Field(max_length=5000)

    @model_validator(mode='after')
    def check_graph(self):
        if self.source==self.sink or max(self.source,self.sink)>=self.n:
            raise ValueError('Source and sink must be distinct in-range vertices')
        if any(a==b or max(a,b)>=self.n for a,b,_ in self.edges):
            raise ValueError('Every arc must join distinct in-range vertices')
        return self


LocalSolveRequest=Annotated[
    RulerRequest|SchurRequest|ResetRequest|BandwidthRequest|AssignmentRequest|MaxFlowRequest,
    Field(discriminator='family'),
]


def certified(family,result,verified,engine):
    if not verified:raise HTTPException(503,'Local optimizer failed independent verification')
    return {'family':family,'status':'solved','answer':result,'verified':True,
            'answer_source':'local_verified_search','search':{'engine':engine},'provider_calls':0,
            'implementation_url':f'/v1/research/solve/local/implementation/{family}'}


def verify_reset_obstruction(maps, prefix, certificate):
    """Check that a surviving pair can never become equal under either symbol."""
    active = set(range(len(maps[0])))
    for symbol in prefix:
        active = {maps[symbol][x] for x in active}
    first = tuple(certificate['initial_pair'])
    closed = {tuple(pair) for pair in certificate['closed_pairs']}
    return (first in closed and set(first) <= active
            and all(0 <= a < b < len(maps[0]) for a,b in closed)
            and all(tuple(sorted((mapping[a],mapping[b]))) in closed
                    for a,b in closed for mapping in maps))


def create_local_solver(search=search_improved):
    slots=BoundedSemaphore(2)

    def solve(request):
        if not slots.acquire(blocking=False):
            raise HTTPException(429,'Local solver is busy; retry shortly',headers={'Retry-After':'1'})
        try:
            if isinstance(request,AssignmentRequest):
                result=minimum_assignment(request.costs)
                response=certified(request.family,result,verify_assignment(request.costs,result),'hungarian')
                if 'deficient_rows' in result:
                    response.update(status='infeasible',answer=None,certificate=result)
                return response
            if isinstance(request,MaxFlowRequest):
                args=(request.n,request.edges,request.source,request.sink)
                result=maximum_flow(*args)
                return certified(request.family,result,verify_flow(*args,result),'dinic')
            params=request.model_dump(mode='json',exclude={'family','prefix','order'})
            task={'family':request.family,'params':params}
            result=search(task,request.prefix,request.order)
        finally:
            slots.release()
        status=result['status']
        if status in ('local_solver_error','verification_failed'):
            raise HTTPException(503,'Local solver unavailable')
        if status=='infeasible':
            certificate=result.get('certificate')
            if not isinstance(request,ResetRequest) or not certificate or not verify_reset_obstruction(request.maps,request.prefix,certificate):
                raise HTTPException(503,'Local impossibility certificate failed verification')
            return {'family':'reset','status':'infeasible','verified':True,'answer':None,
                    'certificate':certificate,'answer_source':'local_verified_search',
                    'search':{'engine':'pair_closure'},'provider_calls':0}
        answer=result.get('answer')
        checked=status=='found' and valid(task,answer)
        if status=='found' and not checked:
            raise HTTPException(503,'Local candidate failed independent verification')
        return {'family':request.family,'status':'solved' if checked else status,
                'answer':answer if checked else None,'verified':checked,
                'answer_source':'local_verified_search' if checked else None,
                'search':{k:result[k] for k in ('engine','nodes','branches') if k in result},
                'provider_calls':0}
    return solve
