"""Bounded constraint propagation and bit-mask subset search for verified certificates."""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from larger_solver_holdout import valid

ROOT=Path(__file__).resolve().parent
PYTHON=ROOT/'.solver-venv/bin/python'
RESET_STATES=65536
RULER_NODES=500000
TIGHT_RULER_NODES=50_000_000
RULER_BINARY=ROOT/'.solver-venv/bin/anchored_ruler_search'


def unmergeable_pairs(maps, initial):
    """Find a closed set of distinct state pairs reachable from an active pair."""
    from itertools import combinations

    for first in combinations(sorted(initial), 2):
        queue = deque([first])
        seen = {first}
        while queue:
            a, b = queue.popleft()
            for mapping in maps:
                child = tuple(sorted((mapping[a], mapping[b])))
                if child[0] == child[1]:
                    break
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
            else:
                continue
            break
        else:
            return {'initial_pair': list(first), 'closed_pairs': [list(pair) for pair in sorted(seen)]}
    return None


def merge_reset_word(maps, initial, bound):
    """Shortest merge words for all state pairs via reverse BFS from diagonal pairs."""
    from itertools import combinations, combinations_with_replacement

    n=len(maps[0])
    reverse={pair:[] for pair in combinations_with_replacement(range(n),2)}
    for pair in reverse:
        a,b=pair
        for symbol,mapping in enumerate(maps):
            successor=tuple(sorted((mapping[a],mapping[b])))
            reverse[successor].append((pair,symbol))
    queue=deque((i,i) for i in range(n))
    distance={pair:0 for pair in queue}
    while queue:
        pair=queue.popleft()
        for parent,_ in reverse[pair]:
            if parent not in distance:
                distance[parent]=distance[pair]+1
                queue.append(parent)
    def word(pair):
        suffix=[]
        while distance[pair]>0:
            a,b=pair
            for symbol,mapping in enumerate(maps):
                child=tuple(sorted((mapping[a],mapping[b])))
                if distance.get(child)==distance[pair]-1:
                    suffix.append(symbol)
                    pair=child
                    break
        return suffix

    states=set(initial);answer=[]
    while len(states)>1:
        choices=[word(pair) for pair in combinations(sorted(states),2) if pair in distance]
        if not choices:return None
        step=min(choices,key=lambda x:(len(x),x))
        if len(answer)+len(step)>bound:return None
        for symbol in step:states={maps[symbol][v] for v in states}
        answer.extend(step)
    return answer


def reset_search(task,prefix,order,*,use_pair_merge=True):
    maps=task['params']['maps'];bound=task['params']['bound'];n=len(maps[0])
    if len(prefix)>bound or any(x not in (0,1) for x in prefix):return {'status':'invalid_prefix'}
    if n>24:return {'status':'unsupported_size','engine':'bitmask_bfs','nodes':0}
    images=[[1<<x for x in symbols] for symbols in maps]
    def transition(mask,symbol):
        output=0
        targets=images[symbol]
        while mask:
            bit=mask&-mask
            output|=targets[bit.bit_length()-1]
            mask^=bit
        return output
    start=(1<<n)-1
    for x in prefix:start=transition(start,x)
    if use_pair_merge:
        initial = [i for i in range(n) if start >> i & 1]
        certificate = unmergeable_pairs(maps, initial)
        if certificate is not None:
            return {'status':'infeasible','engine':'pair_closure','certificate':certificate}
    if n>16 and use_pair_merge:
        suffix=merge_reset_word(maps,initial,bound-len(prefix))
        if suffix is not None:
            return {'status':'found','answer':prefix+suffix,'engine':'pair_merge'}
    queue=deque([(start,len(prefix))]);parents={start:None};expanded=0
    symbols=(1,0) if order=='descending' else (0,1)
    while queue and expanded<RESET_STATES:
        mask,depth=queue.popleft();expanded+=1
        if mask&(mask-1)==0:
            suffix=[]
            while parents[mask] is not None:
                mask,symbol=parents[mask];suffix.append(symbol)
            return {'status':'found','answer':prefix+suffix[::-1],'engine':'bitmask_bfs','nodes':expanded}
        if depth==bound:continue
        for symbol in symbols:
            child=transition(mask,symbol)
            if child not in parents:parents[child]=(mask,symbol);queue.append((child,depth+1))
    return {'status':'budget' if queue else 'no_completion','engine':'bitmask_bfs','nodes':expanded}


@lru_cache(maxsize=256)
def _search(spec):
    request=json.loads(spec);task=request['task'];prefix=request['prefix'];p=task['params'];family=task['family'];order=request['order']
    if family=='reset':return reset_search(task,prefix,order)
    size=p.get('size',p.get('n'))
    if len(prefix)>size:return {'status':'invalid_prefix'}
    if family=='schur' and any(x not in range(4) for x in prefix):return {'status':'invalid_prefix'}
    if family=='bandwidth' and (len(set(prefix))!=len(prefix) or any(x not in range(size) for x in prefix)):return {'status':'invalid_prefix'}
    if family=='ruler' and prefix and (prefix[0]!=0 or prefix!=sorted(set(prefix)) or prefix[-1]>p['bound']):return {'status':'invalid_prefix'}
    if family=='ruler' and prefix in ([],[0]) and p['bound']<=511 and RULER_BINARY.exists():
        tight = 13 <= size <= 18 and bool(p['anchors'])
        budget = TIGHT_RULER_NODES if tight else RULER_NODES
        native_input=' '.join(map(str,[size,p['bound'],budget,len(p['anchors']),*p['anchors']]))
        try:
            result=subprocess.run([str(RULER_BINARY)],input=native_input,text=True,capture_output=True,timeout=18 if tight else 4,check=True)
            result=json.loads(result.stdout)|{'engine':'anchored_bitset'}
            if result['status']!='budget':return result
        except (OSError,subprocess.SubprocessError,ValueError):
            pass
    try:
        result=subprocess.run([str(PYTHON),str(ROOT/'constraint_solver_worker.py')],input=spec,text=True,capture_output=True,timeout=18,check=True)
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:return {'status':'budget','engine':'cp_sat'}
    except (OSError,subprocess.CalledProcessError,ValueError):return {'status':'local_solver_error','engine':'cp_sat'}


def search_improved(task,prefix,order):
    # Send only public task constraints to the worker, never stored witnesses.
    spec=json.dumps({'task':{'family':task['family'],'params':task['params']},'prefix':prefix,'order':order},sort_keys=True)
    result=_search(spec)
    if result.get('status')=='found' and not valid(task,result.get('answer')):
        return {'status':'verification_failed','engine':result.get('engine')}
    return result
