"""Frozen known-unit mathematical/CS retrieval diagnostic; no relevance labels from retrieval."""
import argparse
import json
from pathlib import Path

import numpy as np
from embed_query import QueryEncoder, RETRIEVAL_PREFIX
from fresh_index import digest_file
from math_search import MathIndex

ROOT=Path(__file__).resolve().parent/'data/math/arxiv/frontier_v1'
PLAN=ROOT/'structural_eval_plan.json';RESULT=ROOT/'structural_eval_results.json'
QUESTIONS=[
 ('2107.05928',13,'Determine whether graph planarity is definable in first-order logic with connectivity predicates.'),
 ('2512.00314',5,'Construct an unrolled nondeterministic finite automaton for words of a specified length.'),
 ('2412.17115',3,'Find an approximation guarantee for sparsest cut in a regular graph parameterized by its threshold rank.'),
 ('2410.01779',8,'Define algebraic addition and multiplication operations on neural-network reasoning solutions, including concatenation of hidden nodes.'),
 ('2506.02947',1,'When the size of a complex Fourier matrix is prime, what nonvanishing guarantee holds for its square minors?'),
 ('2506.21315',4,'Define separation for three distinct families of thin oriented tubes in three dimensions.'),
 ('2508.00165',6,'How does an exponential splitting of a linear evolution process bound the associated time-dependent norms?'),
 ('2510.00758',3,'Find distributed pseudocode for computing k-core membership locally in a time-varying graph.'),
 ('2510.00823',19,'Characterize a minimizer of a convex function on a norm ball through a first-order condition involving its boundary.'),
 ('2510.01021',3,'What is the tail bound for the norm of a sum of independent bounded self-adjoint random matrices?')]


def freeze():
    source=ROOT/'frontier.units.jsonl';docs={r['document']['document_id']:r for r in map(json.loads,source.open())};rows=[]
    for paper,ordinal,query in QUESTIONS:
        unit=docs['arxiv:'+paper]['units'][ordinal]
        rows.append({'query':query,'target_unit_id':unit['unit_id'],'document_id':unit['document_id'],'kind':unit['kind']})
    with PLAN.open('x') as f:json.dump({'source_sha256':digest_file(source),'protocol':'Ten development known-unit questions from ten distinct licensed math/CS source papers, authored from inspected statements before retrieval. Compare all core passages with structural-only core passages, query prefix identical to product, rank first passage of designated unit. All questions retained. Document and unit labels are constructed diagnostic targets; other passages may be technically relevant.', 'questions':rows},f,indent=2)


def score():
    plan=json.loads(PLAN.read_text());index=MathIndex(ROOT/'frontier.index.npz',ROOT/'frontier.passages.jsonl')
    if plan['source_sha256']!=index.metadata['source_sha256']:raise RuntimeError('Frozen source mismatch')
    meta=json.loads((Path(__file__).resolve().parent/'data/bge_encoder_manifest.json').read_text())
    encoder=QueryEncoder(meta);rows=[]
    for item in plan['questions']:
        vector=encoder.encode(RETRIEVAL_PREFIX+item['query']);scores=index.vectors@vector;row=dict(item)
        for name,structural in (('all',False),('structural',True)):
            eligible=[i for i,p in enumerate(index.passages) if (p.get('document_field') or '').startswith(('math.','cs.')) and (not structural or p['kind']!='section')]
            order=sorted(eligible,key=lambda i:(-float(scores[i]),index.ids[i]));row[name]=next(j for j,i in enumerate(order,1) if index.passages[i]['unit_id']==item['target_unit_id'])
        rows.append(row)
    summary={name:{'mrr':float(np.mean([1/r[name] for r in rows])),**{f'hit@{k}':sum(r[name]<=k for r in rows) for k in (1,5,10)}} for name in ('all','structural')}
    with RESULT.open('x') as f:json.dump({'plan_sha256':digest_file(PLAN),'index_sha256':digest_file(ROOT/'frontier.index.npz'),'summary':summary,'rows':rows},f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('freeze','score'));a=p.parse_args();freeze() if a.command=='freeze' else score()
