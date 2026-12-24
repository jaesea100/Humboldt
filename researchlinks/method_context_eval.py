"""Compare selectors on identical live candidate pools. Method markers are development labels."""
import json,re,httpx,time
from pathlib import Path
from research_context import select_solver_context

OUT=Path(__file__).resolve().parent/'data/supabase/method_context_v1'
QUERIES=[
('computer_science','How do I search for a shortest reset word in synchronizing automata without storing a full transition tree?',r'bidirectional breadth.first|Patricia'),
('computer_science','Which heuristic can reduce the graph bandwidth in a symmetric matrix reordering problem?',r'Cuth[u i]ll.McKee|BFS width'),
('mathematics','How can a Golomb ruler problem be formulated as an integer optimization problem?',r'mixed.integer linear programming|reformulation.linearization'),
('computer_science','How can I construct de Bruijn sequences using a greedy algorithm for universal cycles?',r'necklace|Lyndon'),
('computer_science','What branching heuristics can help a constraint satisfaction search preserve solutions?',r'proportion of solutions|counting.based search'),
('computer_science','How can precedence-constrained tasks be ordered to minimize energy and completion time?',r'pseudo.size'),
('computer_science','Which search techniques can help find a shortest common supersequence for a collection of strings?',r'opposition.based learning|chemical reaction optimization'),
('mathematics','What conditions imply convergence of Markov chain transition probabilities in total variation?',r'aperiodicity|coupling properties'),
('mathematics','How can one construct irreducible polynomials over finite fields of odd characteristic recursively?',r'composition of an irreducible polynomial|recurrent construction'),
('computer_science','What methods maintain a k-core in a temporal graph when edges change?',r'neighbor|neighbour|core number'),
]

def run(version="baseline"):
    OUT.mkdir(exist_ok=True)
    plan=OUT/'plan.json'
    if not plan.exists():
        with plan.open('x') as f:json.dump(QUERIES,f,indent=2)
    assert json.loads(plan.read_text())==[list(x) for x in QUERIES]
    url='http://127.0.0.1:8768'
    with httpx.Client(timeout=90) as client:
        page=client.get(url+'/playground');page.raise_for_status()
        token=re.search(r"const token='([0-9a-f]{64})'",page.text)[1]
        client.headers['Authorization']='Bearer '+token
        rows=[]
        for i,(target,problem,pattern) in enumerate(QUERIES):
            file=OUT/f'{version}_{i}.json' if version!='baseline' else OUT/f'{i}.json'
            if file.exists():body=json.loads(file.read_text())
            else:
                r=client.post(url+'/v1/research/discover',json={'problem':problem,'target_discipline':target,'ranking':'embedding','solver_context':True,'top_k':2,'donor_top_k':2})
                r.raise_for_status();body=r.json()
                with file.open('x') as f:json.dump(body,f)
            result=body['solver_context']['results']
            hits=sum(bool(re.search(pattern,x['text'],re.I)) for x in result)
            rows.append({'id':i,'hits':hits,'count':len(result),'titles':[x['title'] for x in result]})
            print(i,hits,rows[-1]['titles'],flush=True)
        with (OUT/f'{version}.json').open('x') as f:json.dump(rows,f,indent=2)

if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else 'baseline')
