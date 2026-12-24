"""Fresh anchored cases with known feasibility and no model or witness lookup during search."""
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
import json
from pathlib import Path
import random
from time import perf_counter

from improved_local_search import search_improved
from larger_solver_holdout import valid

OUT=Path(__file__).resolve().parent/'data/supabase/ruler_span_v1'
SOURCE='https://bth.diva-portal.org/smash/get/diva2%3A836625/FULLTEXT01.pdf#page=118'


def run():
    rng=random.Random(723190)
    tasks=[]
    for gaps in ((2,3,20,12,6,16,11,15,4,9,1,7),(4,2,14,15,17,7,18,1,8,3,10,23,5)):
        ruler=[0,*accumulate(gaps)]
        for i in range(4):
            marks=[ruler[-1]-x for x in reversed(ruler)] if i%2 else ruler
            params={'size':len(marks),'bound':marks[-1]+int(i==3),'anchors':sorted(rng.sample(marks[1:-1],3))}
            task={'family':'ruler','params':params}
            assert valid(task,marks)
            tasks.append(task)
    with (OUT/'fresh_plan.json').open('x') as f:
        json.dump({'source':SOURCE,'tasks':tasks,'seed':723190,'protocol':'All eight new anchor combinations, sizes 13 and 14, including two relaxed bounds. Same underlying known constructions. Verify every answer using the independent pair-difference checker.'},f,indent=2)
    def solve(t):
        start=perf_counter()
        r=search_improved(t,[],'constrained_first')
        if r['status']=='found':assert valid(t,r['answer'])
        return {**r,'seconds':perf_counter()-start}
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(solve,tasks))
    report={'solved':sum(r['status']=='found' for r in rows),'count':len(rows),'rows':rows}
    with (OUT/'fresh_results.json').open('x') as f:json.dump(report,f,indent=2)
    print(report['solved'],report['count'],[r['status'] for r in rows])


if __name__=='__main__':run()
