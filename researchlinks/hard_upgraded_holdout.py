"""Freeze new ruler and graph instances where the upgraded default search still stops."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import random

from actionable_solver_pilot import OUT as REFERENCES
from improved_local_search import RULER_BINARY, RULER_NODES, search_improved
from larger_solver_holdout import valid
from tool_solver_pilot import run

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/supabase/hard_upgraded_holdout_v1'
RULER_GAPS=[
 (4,16,10,27,2,3,14,24,11,12,13,8,1,6),
 (1,3,7,15,6,24,12,8,39,2,17,16,13,5,9),
 (5,2,10,35,4,11,13,1,19,22,16,21,6,3,23,8),
 (2,8,12,31,3,26,1,6,9,32,18,5,14,21,4,13,11),
 (1,5,19,7,40,28,8,12,10,23,16,18,3,14,27,2,9,4),
 (1,7,3,57,9,17,22,5,32,21,2,23,12,4,29,3,12,19,24),
]
SOURCE='https://bth.diva-portal.org/smash/get/diva2%3A836625/FULLTEXT01.pdf#page=118'
PER_FAMILY=4


def dump(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,indent=2)


def merge_pairs(maps):
    def pair_word(a,b):
        first=tuple(sorted((a,b)));queue=deque([(first,[])]);seen={first}
        while queue:
            (x,y),word=queue.popleft()
            if x==y:return word
            for symbol,mapping in enumerate(maps):
                nxt=tuple(sorted((mapping[x],mapping[y])))
                if nxt not in seen:seen.add(nxt);queue.append((nxt,word+[symbol]))
        return None
    states=set(range(len(maps[0])));answer=[]
    while len(states)>1:
        options=[w for i,a in enumerate(sorted(states)) for b in sorted(states)[i+1:] if (w:=pair_word(a,b)) is not None]
        if not options:return None
        prefix=min(options,key=lambda w:(len(w),w));answer.extend(prefix)
        for symbol in prefix:states={maps[symbol][x] for x in states}
    return answer


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=random.Random(739059)
    refs={r['task']['family']:r['reference'] for r in json.loads((REFERENCES/'plan.json').read_text())['rows']}
    refs['ruler']=refs['ruler']|{'analyst_method_adaptation':'Start with all required marks present. Keep the set of distances already used. When extending a partial solution, compute each candidate mark’s distances to the current marks, reject collisions, and remove incompatible candidates before branching. If a bounded search with a chosen prefix stalls, try a shorter prefix or a different variable order.'}
    refs['reset']=refs['reset']|{'analyst_method_adaptation':'Use subset states and shorten the active set before asking the bounded solver to finish. A feasible prefix that merges states can steer search away from the very large full-set frontier. For two active states, search their pair graph for a word reaching a diagonal pair; then apply that word to the entire active set and repeat.'}
    candidates=[]
    for i,gaps in enumerate(RULER_GAPS):
        base=[0,*accumulate(gaps)];bound=base[-1]
        w=sorted(bound-x for x in base) if i%2 else base
        anchors=sorted(rng.sample(w[4:-5],2))
        p={'size':len(w),'bound':bound,'anchors':anchors}
        t={'id':f'ruler-hard-{i+1:02d}','family':'ruler','discipline':'mathematics','params':p,
           'problem':f'Complete a {len(w)}-mark Golomb ruler beginning at 0, ending at most {bound}, and containing required marks {anchors}. All positive pairwise differences must be unique. Return the marks as an increasing integer array.'}
        if valid(t,w):candidates.append((t,w))
    for i in range(28):
        n=19+i%3
        first=rng.sample(range(n),n);second=rng.sample(range(n),n)
        a,b=rng.sample(range(n),2);second[a]=second[b];maps=[first,second]
        w=merge_pairs(maps)
        if w is None or len(w)>64:continue
        t={'id':f'reset-hard-{i+1:02d}','family':'reset','discipline':'computer_science',
           'params':{'maps':maps,'bound':64},'problem':f'Find a reset word of at most 64 symbols for a binary automaton on states 0 through {n-1}. Successor lists for symbols 0 and 1 are {maps}. Apply the symbols left to right to the entire initial state set. Return a binary integer array whose final image is a singleton.'}
        assert valid(t,w);candidates.append((t,w))
    def screen(pair):
        t,w=pair
        result=search_improved(t,[],'constrained_first')
        accepted=result['status']=='budget'
        print(t['id'],result['status'],flush=True)
        return t,w,result,accepted
    selected=[];audit=[];counts={};witnesses={}
    for family in ('ruler','reset'):
        family_candidates=[pair for pair in candidates if pair[0]['family']==family]
        for i in range(0,len(family_candidates),4):
            with ThreadPoolExecutor(max_workers=4) as pool:
                screened=list(pool.map(screen,family_candidates[i:i+4]))
            for t,w,check,accepted in screened:
                chosen=accepted and counts.get(family,0)<PER_FAMILY
                audit.append({'id':t['id'],'status':check['status'],'selected':chosen})
                if chosen:
                    selected.append({'task':t,'reference':refs[family]});witnesses[t['id']]=w
                    counts[family]=counts.get(family,0)+1
            if counts.get(family,0)==PER_FAMILY:break
    if counts!={'ruler':PER_FAMILY,'reset':PER_FAMILY}:raise RuntimeError(f'Insufficient screened tasks: {counts}')
    dump('rows.json',selected);dump('witnesses.json',witnesses);dump('screen.json',audit)
    dump('screen_plan.json',{'sources':[SOURCE],'seed':739059,'per_family':PER_FAMILY,
        'hashes':{n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ('rows.json','witnesses.json','screen.json')},
        'protocol':'Select first four independently feasible instances per family where the improved empty-prefix default search exhausts its bound. Screen before any model calls. Ruler witness gaps are tabulated mathematical facts, optionally reflected, with fixed random required marks. Automata are newly generated; independent pair merging supplies feasibility witnesses. Results measure two construction families. Compare identical verified API fallback and local tools, with or without updated sourced method notes.'})


def evaluate():
    p=json.loads((OUT/'screen_plan.json').read_text())
    if any(hashlib.sha256((OUT/n).read_bytes()).hexdigest()!=h for n,h in p['hashes'].items()):raise RuntimeError('Frozen data changed')
    search_settings={'ruler_engine':'anchored bitset search with CP-SAT fallback','ruler_nodes':RULER_NODES,
                     'cp_sat_deterministic_time':3,'cp_sat_wall_seconds':12,'cp_sat_workers':1,
                     'native_binary_sha256':hashlib.sha256(RULER_BINARY.read_bytes()).hexdigest()}
    run(verified_api=True,frozen_rows=json.loads((OUT/'rows.json').read_text()),output_dir=OUT,search_backend=search_improved,search_configuration=search_settings)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('freeze','run'));a=parser.parse_args()
    {'freeze':freeze,'run':evaluate}[a.command]()
