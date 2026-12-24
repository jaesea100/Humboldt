"""Blinded candidate packets for a chat-model experiment. No external API calls."""
import json,sys,random
from pathlib import Path
import numpy as np
from scientific_inputs import ROOT,inputs
from scientific_benchmark import matrices,units,project_test,scores
from scientific_embed import key
from representation import BOUNDARY
import re

DIR=ROOT/'llm'
PACK=DIR/'packets.json'
CHOICES=DIR/'rankings.jsonl'
PLAN=dict(sample='175 reused ScholarCatalyst projects, no exclusions. Top three BGE per supplied pool, shuffled.',
          instruction='Rank A B C by whether a concrete method, mechanism or insight transfers to the stated problem under its constraints. Prefer a usable match over shared topic. No outside lookups. Return all three in order.',
          primary='Paired mean reciprocal rank difference vs BGE. Remaining positions unchanged. Two-sided project swaps and 95% paired bootstrap, seed 20261221. Top1 descriptive.',
          evaluator='Chat model in this session, single pass, no author labels, rationales or BGE ranks shown in packets.')
VERB=re.compile(r'\b(propos\w*|introduc\w*|leverag\w*|present\w*|develop\w*|design\w*|via|using|through|by|based on|show|find)\b',re.I)


def snippet(abstract):
    parts=[p.strip() for p in BOUNDARY.split(abstract) if p.strip()]
    return max(parts,key=lambda x:len(set(VERB.findall(x)))+int(70<len(x)<300))[:165]


def create():
    questions,docs=inputs('scholar')
    mat,_=matrices('scholar',questions,docs)
    pools=units('scholar',questions,docs)
    ix={p:i for i,p in enumerate(docs)}
    cards=[]; answers=[]
    rng=random.Random(11702026)
    for j,(q,text) in enumerate(questions.items()):
        _,pool,pos=pools[q]
        ordered=sorted(pool,key=lambda p:(-mat[j,ix[p]],p))
        shown=ordered[:3]
        rng.shuffle(shown)
        cards.append(dict(question=text[:245],options=[docs[p][0]+' | '+snippet(docs[p][1]) for p in shown]))
        answers.append(dict(query=q,shown=shown,ordered=ordered,pos=sorted(pos)))
    assert len(cards)==175
    return cards,answers


def check(order):
    if sorted(order)!=list('ABC'): raise ValueError(order)


def read():
    data=json.loads(PACK.read_text())
    if data['plan']!=PLAN or data['hash']!=key(data['cards']):raise ValueError('Changed packets')
    return data['cards']


def rankings():
    rows=[] if not CHOICES.exists() else list(map(json.loads,CHOICES.read_text().splitlines()))
    for i,r in enumerate(rows):
        assert i==r['index']
        check(r['order'])
    return [r['order'] for r in rows]


def commit(start,orders):
    cards=read()
    if start!=len(rankings()) or start+len(orders)>len(cards):raise ValueError('Wrong batch')
    for order in orders:check(order)
    with CHOICES.open('a') as f:
        for i,order in enumerate(orders,start):
            print(json.dumps(dict(index=i,order=order)),file=f)


def score():
    orders=rankings()
    if len(orders)!=175:raise ValueError('Finish whole sample before scoring')
    cards,answers=create()
    assert cards==read()
    ref=json.loads((ROOT/'scholar_results.json').read_text())['rows']
    rows=[]
    for r,choice,old in zip(answers,orders,ref):
        ranked=[r['shown']['ABC'.index(c)] for c in choice]+r['ordered'][3:]
        bge=scores(r['ordered'],set(r['pos']))
        assert bge==old['bge'] and old['query']==r['query']
        rows.append(dict(query=r['query'],bge=bge,llm=scores(ranked,set(r['pos']))))
    result=project_test(*[[r[k]['rr'] for r in rows] for k in ['llm','bge']])
    print(result)
    print({k:sum(r[k]['hit1'] for r in rows) for k in ['llm','bge']})
    (DIR/'results.json').write_text(json.dumps(dict(plan=PLAN,primary=result,rows=rows),indent=2))


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':
        DIR.mkdir(exist_ok=True)
        cards,_=create()
        with PACK.open('x') as f:json.dump(dict(plan=PLAN,cards=cards,hash=key(cards)),f)
    elif cmd=='score': score()
    elif cmd=='batch':
        if len(sys.argv)>2:commit(int(sys.argv[2]),sys.argv[3:])
        i=len(rankings())
        for j,r in enumerate(read()[i:i+10],i):
            print(j,r['question'])
            for c,p in zip('ABC',r['options']):print(c,p)
