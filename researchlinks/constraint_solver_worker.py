"""Fixed CP-SAT models. Reads only a structured task and optional prefix from stdin."""
import itertools
import json
import sys

from ortools.sat.python import cp_model


def solve(task, prefix, order):
    p=task['params'];family=task['family'];model=cp_model.CpModel()
    if family=='ruler':
        count=p['size'];bound=p['bound']
        variables=[model.new_int_var(i,bound-(count-i-1),f'mark_{i}') for i in range(count)]
        model.add(variables[0]==0)
        gaps=[]
        for i,j in itertools.combinations(range(count),2):
            minimum=(j-i)*(j-i+1)//2
            gap=model.new_int_var(minimum,bound,f'gap_{i}_{j}')
            model.add(gap==variables[j]-variables[i]);gaps.append(gap)
        model.add_all_different(gaps)
        for anchor in p['anchors']:
            index=model.new_int_var(0,count-1,f'index_{anchor}')
            model.add_element(index,variables,anchor)
        for i,x in enumerate(prefix):model.add(variables[i]==x)
    elif family=='schur':
        count=p['n'];a=p['a']
        colors=[[model.new_bool_var(f'color_{i}_{c}') for c in range(4)] for i in range(count)]
        for row in colors:model.add_exactly_one(row)
        if not prefix:model.add(colors[0][0]==1)
        for i,c in enumerate(prefix):model.add(colors[i][c]==1)
        triples={tuple(sorted({x-1,y-1,x+a*y-1})) for x in range(1,count+1) for y in range(1,(count-x)//a+1)}
        for triple in sorted(triples):
            for c in range(4):model.add_bool_or([colors[i][c].Not() for i in triple])
        variables=[v for row in colors for v in row]
    elif family=='bandwidth':
        count=p['n']
        variables=[model.new_int_var(0,count-1,f'position_{i}') for i in range(count)]
        model.add_all_different(variables)
        for a,b in p['edges']:
            model.add(variables[a]-variables[b]<=p['bound'])
            model.add(variables[b]-variables[a]<=p['bound'])
        for i,vertex in enumerate(prefix):model.add(variables[vertex]==i)
        if not prefix:
            # Every layout has a reversal, so orient one edge arbitrarily.
            a,b=p['edges'][0];model.add(variables[a]<variables[b])
    else:
        return {'status':'unsupported_family'}
    if order!='constrained_first':
        model.add_decision_strategy(variables,cp_model.CHOOSE_FIRST,
                                    cp_model.SELECT_MIN_VALUE if order=='ascending' else cp_model.SELECT_MAX_VALUE)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=173
    solver.parameters.max_deterministic_time=3.0
    solver.parameters.max_time_in_seconds=12
    if order!='constrained_first':solver.parameters.search_branching=cp_model.PARTIAL_FIXED_SEARCH
    status=solver.solve(model)
    result={'status':'no_completion' if status==cp_model.INFEASIBLE else 'budget',
            'engine':'cp_sat','branches':solver.num_branches}
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        if family=='schur':answer=[next(c for c,v in enumerate(row) if solver.value(v)) for row in colors]
        elif family=='bandwidth':answer=sorted(range(count),key=lambda i:solver.value(variables[i]))
        else:answer=[solver.value(v) for v in variables]
        result.update(status='found',answer=answer)
    return result


if __name__=='__main__':
    request=json.load(sys.stdin)
    print(json.dumps(solve(request['task'],request['prefix'],request['order'])))
