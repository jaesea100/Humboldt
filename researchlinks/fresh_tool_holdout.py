"""Generate fresh locally screened instances and run the verified tool API comparison."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random

from actionable_solver_pilot import OUT as REFERENCES
from larger_solver_holdout import valid, schur, reset_word
from tool_solver_pilot import NODES, search, run

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/supabase/fresh_tool_holdout_v1'
FAMILIES=('ruler','schur','reset','bandwidth')


def dump(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,indent=2)


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=random.Random(8130673)
    refs={r['task']['family']:r['reference'] for r in json.loads((REFERENCES/'plan.json').read_text())['rows']}
    results=[];witnesses={};counts=Counter();screen=[]
    def consider(family,params,problem,witness=None):
        counts[family]+=1
        t={'id':f'{family}-fresh-{counts[family]:03d}','family':family,'discipline':'mathematics' if family in FAMILIES[:2] else 'computer_science','params':params,'problem':problem}
        check=search(t,[],'constrained_first')
        accepted=check['status']=='budget'
        if accepted and family=='reset':
            witness=reset_word(params['maps'])
            accepted=witness is not None and len(witness)<=params['bound']
        if accepted:
            assert valid(t,witness),t['id']
            results.append({'task':t,'reference':refs[family]})
            witnesses[t['id']]=witness
        screen.append({'id':t['id'],'family':family,'default_search':check['status'],'nodes':check.get('nodes',0),'accepted':accepted})
        if accepted:print(t['id'],'accepted',flush=True)
        return accepted
    bases=([0,1,5,12,25,27,35,41,44],[0,1,6,10,23,26,34,41,53,55],[0,1,4,13,28,33,47,54,64,70,72],[0,2,6,24,29,40,43,55,68,75,76,85])
    variants=[(base,scale,ref) for base in bases for scale in (1,2,3) for ref in (False,True)]
    rng.shuffle(variants)
    selected=0
    for base,scale,reflect in variants:
        if len({b-a for a,b in itertools.combinations(base,2)})!=len(base)*(len(base)-1)//2:continue
        w=sorted(scale*(base[-1]-x if reflect else x) for x in base)
        # Avoid repeating a frozen ruler simply by giving its old anchor set.
        anchors=sorted(rng.sample(w[3:-2],2));bound=w[-1]
        params={'size':len(w),'bound':bound,'anchors':anchors}
        selected+=consider('ruler',params,f'Construct a Golomb ruler with {len(w)} distinct marks beginning at zero, ending at most {bound}, containing marks {anchors}. Every positive pairwise difference must be distinct. Return all marks in increasing order.',w)
        if selected==4:break
    assert selected==4
    for n in (40,42,43,44):
        w=schur(n,1,4)
        assert consider('schur',{'n':n,'a':1},f'Give a four-coloring of 1 through {n} with no monochromatic triple x+y=z, allowing x=y. Return {n} color integers 0..3 in point order.',w)
    selected=0
    for _ in range(150):
        n=16;permutation=rng.sample(range(n),n)
        second=rng.sample(range(n),n);a,b=rng.sample(range(n),2);second[a]=second[b]
        maps=[permutation,second];bound=64
        selected+=consider('reset',{'maps':maps,'bound':bound},f'Find a reset word of length at most {bound} for the binary automaton on states 0 through {n-1}. Successor tables for symbols 0 and 1 are {maps}. Apply symbols left to right to the full set of states and reach a singleton. Return its binary symbol list.')
        if selected==4:break
    assert selected==4
    selected=0
    for _ in range(100):
        n=25;bound=4;w=rng.sample(range(n),n)
        edges=sorted(tuple(sorted((w[i],w[j]))) for i in range(n) for j in range(i+1,min(n,i+bound+1)) if j==i+1 or rng.random()<.58)
        selected+=consider('bandwidth',{'n':n,'bound':bound,'edges':edges},f'Find a bandwidth-at-most-{bound} layout for the undirected graph on vertices 0 through {n-1} with edges {edges}. Return a permutation whose edge endpoints are at most {bound} positions apart.',w)
        if selected==4:break
    assert selected==4
    dump('rows.json',results);dump('witnesses.json',witnesses);dump('screen.json',screen)
    hashes={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in ('rows.json','witnesses.json','screen.json')}
    dump('screen_plan.json',{'hashes':hashes,'seed':8130673,'families':list(FAMILIES),'per_family':4,'nodes':NODES,
        'protocol':'Use fixed candidate generators and retain four feasible tasks per family only when the unchanged search with empty prefix and default constrained-first order reaches its node cap. Freeze before paid calls. No model outputs used in selection. Prior family-level source excerpts and method notes are reused. Instances are synthetic and families are dependent; Schur ranges are nested and ruler instances can share a construction family. Primary endpoint: paired verified API solve count across all 16 tasks, both arms same tools, fallback, and limits.'})


def evaluate():
    p=json.loads((OUT/'screen_plan.json').read_text())
    if any(hashlib.sha256((OUT/n).read_bytes()).hexdigest()!=h for n,h in p['hashes'].items()):raise RuntimeError('Frozen screen inputs changed')
    run(verified_api=True,frozen_rows=json.loads((OUT/'rows.json').read_text()),output_dir=OUT)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=('freeze','run'));args=a.parse_args()
    {'freeze':freeze,'run':evaluate}[args.command]()
