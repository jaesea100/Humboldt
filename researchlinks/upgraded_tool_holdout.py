"""Replay the exact frozen hard holdout with upgraded local search in both arms."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from fresh_tool_holdout import OUT as ORIGINAL
from improved_local_search import ROOT, PYTHON, RESET_STATES, search_improved
from tool_solver_pilot import run

OUT=ORIGINAL.with_name('fresh_tool_holdout_upgraded_v2')


def rows():
    plan=json.loads((ORIGINAL/'screen_plan.json').read_text())
    if any(hashlib.sha256((ORIGINAL/n).read_bytes()).hexdigest()!=h for n,h in plan['hashes'].items()):
        raise RuntimeError('Original frozen holdout changed')
    return json.loads((ORIGINAL/'rows.json').read_text())


def audit():
    OUT.mkdir(exist_ok=True)
    tasks=[r['task'] for r in rows()]
    def check(task):
        result=search_improved(task,[],'constrained_first')
        print(task['id'],result['status'],flush=True)
        return {'id':task['id'],'family':task['family'],**result}
    with ThreadPoolExecutor(max_workers=4) as pool:report=list(pool.map(check,tasks))
    with (OUT/'local_audit.json').open('x') as f:json.dump(report,f,indent=2)
    print(dict(Counter(r['status'] for r in report)))


def evaluate():
    if not PYTHON.exists() or not (OUT/'local_audit.json').exists():raise RuntimeError('Missing local dependency or audit')
    settings={'engine':'CP-SAT and bit-mask subset BFS','ortools':'9.15.6755','cp_sat_deterministic_time':3,
              'cp_sat_wall_seconds':12,'cp_sat_workers':1,'reset_state_limit':RESET_STATES,
              'original_rows_sha256':hashlib.sha256((ORIGINAL/'rows.json').read_bytes()).hexdigest(),
              'source_hashes':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('constraint_solver_worker.py','improved_local_search.py')}}
    run(verified_api=True,frozen_rows=rows(),output_dir=OUT,search_backend=search_improved,search_configuration=settings)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('audit','run'));a=parser.parse_args()
    {'audit':audit,'run':evaluate}[a.command]()
