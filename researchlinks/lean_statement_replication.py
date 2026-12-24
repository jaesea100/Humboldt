"""Independent confirmatory test of frozen statement-only three-list fusion."""
import argparse
import json

import numpy as np

from fresh_index import digest_file
from lean_bm25 import LeanBM25Index, LeanStatementFusionIndex
from lean_premise_eval import ROOT, HASHES, ordered, read_sources
from lean_premise_holdout import paired
from lean_search import LeanLexicalIndex
from lean_statement_recall import metrics

OUT = ROOT / 'statement_fusion_replication'
PLAN = OUT / 'plan.json'
RESULT = OUT / 'results.json'
N = 256


def make_plan(queries, labels):
    previous = [ROOT / name for name in ('plan.json', 'holdout/plan.json', 'bm25_holdout/plan.json',
                'chat_holdout/plan.json', 'chat_statement_holdout/plan.json', 'statement_recall_holdout/plan.json')]
    used = set().union(*(set(json.loads(p.read_text())['query_ids']) for p in previous))
    texts = {queries[q] for q in used}
    positives = set().union(*(labels[q] for q in used))
    selected = []
    for q in ordered(labels, 'researchlinks-statement-fusion-replication-v1'):
        if q in used or queries[q] in texts or labels[q] & positives:
            continue
        selected.append(q)
        texts.add(queries[q])
        if len(selected) == N:
            break
    if len(selected) != N:
        raise ValueError('Insufficient fresh proof states')
    return {'source_hashes': HASHES, 'prior_plan_hashes': [digest_file(p) for p in previous],
            'index_manifests': {name: digest_file(ROOT / name / 'manifest.json')
                                for name in ('statement_lexical', 'statement_bm25')},
            'query_ids': selected, 'protocol': ('Independent 256-query comparison searching all 180944 statement records. '
                'Disjoint query IDs, exact query text and labeled premise IDs from previous samples. Fixed full-state character '
                'TF-IDF versus equal-weight three-list RRF of full-state character TF-IDF, full-state BM25 and goal-only '
                'character TF-IDF, depth 1000 and constant 60 as in statement_recall_holdout. One primary contrast of Hit@20; '
                'secondary MRR@100, Hit@10/50/100 and macro recall at 10/20/50/100. All queries, fixed paired bootstrap and '
                'two-sided sign-flip test. Nominal inference due to missing theorem clusters. No tuning after scoring.')}


def score(plan, queries, labels):
    corpus = ROOT / 'statements.jsonl'
    char = LeanLexicalIndex(corpus, ROOT / 'statement_lexical')
    bm25 = LeanBM25Index(corpus, ROOT / 'statement_bm25')
    fusion = LeanStatementFusionIndex(char, bm25)
    rows = []
    for i, q in enumerate(plan['query_ids'], 1):
        state = queries[q]
        row = {'query_id': q}
        for name, index in (('baseline', char), ('fusion', fusion)):
            found = index.query(state, limit=100)
            row[name] = metrics([record['_id'] for record, _ in found], labels[q])
        rows.append(row)
        if i % 32 == 0:
            print(f'Scored {i}/{N}', flush=True)
    summary = {method: {metric: float(np.mean([row[method][metric] for row in rows]))
                         for metric in rows[0][method]} for method in ('baseline', 'fusion')}
    comparison = paired([r['fusion']['hit@20'] for r in rows], [r['baseline']['hit@20'] for r in rows])
    return {'plan_hash': digest_file(PLAN), 'candidate_count': len(char.ids), 'query_count': len(rows),
            'summary': summary, 'primary_comparison': comparison, 'rows': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'score'))
    args = parser.parse_args()
    _, queries, labels = read_sources()
    frozen = make_plan(queries, labels)
    OUT.mkdir(exist_ok=True)
    if args.command == 'freeze':
        with PLAN.open('x') as f:
            json.dump(frozen, f, indent=2)
        print(f'Frozen {N} new proof states')
    else:
        if frozen != json.loads(PLAN.read_text()) or RESULT.exists():
            raise ValueError('Frozen plan changed or existing result')
        result = score(frozen, queries, labels)
        with RESULT.open('x') as f:
            json.dump(result, f, indent=2)
        print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
