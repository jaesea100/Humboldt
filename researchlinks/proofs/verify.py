"""Rebuild the saved instance proofs from the original transition tables and cost matrices."""
import json
from pathlib import Path
from obstruction import LIBRARY, reset_proof, assignment_proof, check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT/'data/supabase'


def read(path):
    return json.loads((DATA/path).read_text())


def generate():
    text = LIBRARY
    tasks = read('problem_router_v1/plan.json')['cases']
    reset_cases = [(row['id'],tasks[row['id']]['task']['maps'],row['certificate'])
                   for row in read('problem_router_v1/obstruction_replay.json')]
    reset_cases.extend((100+i,row['task']['maps'],row['response']['certificate'])
                       for i,row in enumerate(read('problem_router_v1/closure_validation.json')) if not row['possible'])
    for i,maps,cert in reset_cases:
        text += reset_proof(i,maps,cert)
    tasks = read('sparse_assignment_v1/fresh_plan.json')['cases']
    assignment_cases = [(r['id'],tasks[r['id']]['masked'],r['response']['certificate'])
                        for r in read('sparse_assignment_v1/fresh.json') if r['expected'] is None]
    from random import Random
    rng = Random(52709)
    for row in read('sparse_assignment_v1/random_validation.json')['rows']:
        i = row['id']
        n = 1+i%20
        m = n+i%4
        matrix = [[None if rng.random()<(i%10)/10 else rng.randint(-200,200) for _ in range(m)] for _ in range(n)]
        if row['expected'] is None:
            assignment_cases.append((100+i,matrix,row['certificate']))
    for i,matrix,cert in assignment_cases:
        text += assignment_proof(i,matrix,cert)
    return text


if __name__ == '__main__':
    output = check(generate(),timeout=90)
    print('Lean verified',output.count('depends on axioms:'),'instance proofs')
    print('Reset:',output.count("'reset"),'assignment:',output.count("'assignment"))
