"""Zero-credit matched check of pair merging on a different random automaton sample."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

from improved_local_search import reset_search
from larger_solver_holdout import valid

OUT=Path(__file__).resolve().parent/'data/supabase/pair_merge_replication_v1'
SEED=640109314
COUNT=16


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=random.Random(SEED);tasks=[]
    for i in range(COUNT):
        n=18+i%5
        a=rng.sample(range(n),n);b=rng.sample(range(n),n)
        x,y=rng.sample(range(n),2);b[x]=b[y]
        tasks.append({'id':i+1,'family':'reset','params':{'maps':[a,b],'bound':64}})
    with (OUT/'plan.json').open('x') as f:
        json.dump({'seed':SEED,'tasks':tasks,'protocol':'All 16 independently generated automata retained. Each has one permutation and one rank n−1 map, with 18–22 states. No feasibility or outcome filtering. Same input and original subset BFS bound, compared with pair merging before subset BFS. Verify exact reset certificates locally. Zero provider calls.'},f,indent=2)
    def evaluate(task):
        row={'id':task['id']}
        for arm,enabled in [('subset_bfs',False),('pair_merge_then_bfs',True)]:
            start=perf_counter()
            result=reset_search(task,[],'constrained_first',use_pair_merge=enabled)
            ms=(perf_counter()-start)*1000
            if result['status']=='found':assert valid(task,result['answer'])
            row[arm]=result|{'wall_ms':ms}
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(evaluate,tasks))
    summary={name:dict(Counter(r[name]['status'] for r in rows)) for name in ('subset_bfs','pair_merge_then_bfs')}
    with (OUT/'results.json').open('x') as f:json.dump({'summary':summary,'rows':rows,'paid_calls':0},f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
