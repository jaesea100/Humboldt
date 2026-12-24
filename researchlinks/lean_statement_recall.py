"""Frozen full-library comparison of statement-only premise candidate generation."""
import argparse
import json

import numpy as np

from fresh_index import digest_file
from lean_bm25 import LeanBM25Index
from lean_bm25_eval import rank
from lean_premise_eval import ROOT, HASHES, ordered, read_sources
from lean_premise_holdout import paired
from lean_search import LeanLexicalIndex


OUT = ROOT / 'statement_recall_holdout'
PLAN = OUT / 'plan.json'
RESULT = OUT / 'results.json'
METHODS = ('char_tfidf', 'bm25', 'goal_char', 'fusion')
DEPTHS = (10, 20, 50, 100)


def plan(queries, labels):
    previous = [ROOT / name for name in ('plan.json', 'holdout/plan.json', 'bm25_holdout/plan.json',
                'chat_holdout/plan.json', 'chat_statement_holdout/plan.json')]
    used = set().union(*(set(json.loads(p.read_text())['query_ids']) for p in previous))
    used_texts = {queries[q] for q in used}
    used_positives = set().union(*(labels[q] for q in used))
    selected = []
    seen = set()
    for q in ordered(labels, 'researchlinks-lean-statement-recall-v1'):
        if q in used or queries[q] in used_texts or queries[q] in seen or labels[q] & used_positives:
            continue
        selected.append(q)
        seen.add(queries[q])
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError('Insufficient fresh proof states')
    return {'source_hashes': HASHES, 'prior_plan_hashes': [digest_file(p) for p in previous],
            'index_manifests': {name: digest_file(ROOT / name / 'manifest.json')
                                for name in ('statement_lexical', 'statement_bm25')},
            'query_ids': selected, 'protocol': ('128 hash-selected proof states disjoint from prior samples by ID, exact text and positive ID. '
                'Full statement-only corpus. Compare full-state character TF-IDF, full-state token BM25, '
                'goal-only character TF-IDF (text following first turnstile, otherwise full state), and equal-weight three-list '
                'RRF (constant 60, depth 1000 per list). Primary Hit@20; secondary MRR@100, Hit@10/50/100 '
                'and macro recall at 10/20/50/100. All 128 queries retained. Paired query bootstrap and sign-flips '
                'with Holm correction for three primary contrasts against full-state character TF-IDF. '
                'Nominal uncertainty because theorem and file clusters are absent. No tuning after scoring.')}


def metrics(order, positives):
    ranks = [i for i, cid in enumerate(order[:100], 1) if cid in positives]
    return {'mrr@100': 1 / min(ranks) if ranks else 0,
            **{f'hit@{k}': int(any(r <= k for r in ranks)) for k in DEPTHS},
            **{f'recall@{k}': sum(r <= k for r in ranks) / len(positives) for k in DEPTHS}}


def evaluate(frozen, queries, labels):
    statements = ROOT / 'statements.jsonl'
    char = LeanLexicalIndex(statements, ROOT / 'statement_lexical')
    bm25 = LeanBM25Index(statements, ROOT / 'statement_bm25')
    if char.ids != bm25.ids or char.metadata['corpus_sha256'] != bm25.metadata['corpus_sha256']:
        raise ValueError('Statement indices disagree')
    ids = char.ids
    rows = []
    for i, q in enumerate(frozen['query_ids'], 1):
        state = queries[q]
        goal = state.partition('⊢')[2].strip() or state
        orders = {'char_tfidf': rank((char.matrix @ char.vectorizer.transform([state]).T).toarray().ravel(), ids),
                  'bm25': rank(bm25.scores(state), ids),
                  'goal_char': rank((char.matrix @ char.vectorizer.transform([goal]).T).toarray().ravel(), ids)}
        fused = np.zeros(len(ids))
        for order in orders.values():
            fused[order] += 1 / (60 + np.arange(1, len(order) + 1))
        orders['fusion'] = rank(fused, ids)
        rows.append({'query_id': q, **{name: metrics([ids[j] for j in order], labels[q])
                                      for name, order in orders.items()}})
        if i % 16 == 0:
            print(f'Scored {i}/{len(frozen["query_ids"])}', flush=True)
    summary = {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in rows[0][name]}
               for name in METHODS}
    comparisons = {name: paired([row[name]['hit@20'] for row in rows],
                                [row['char_tfidf']['hit@20'] for row in rows]) for name in METHODS[1:]}
    adjusted = 0
    for i, name in enumerate(sorted(comparisons, key=lambda name: comparisons[name]['p'])):
        adjusted = max(adjusted, min(1, (len(comparisons) - i) * comparisons[name]['p']))
        comparisons[name]['holm_p'] = adjusted
    return {'plan_hash': digest_file(PLAN), 'candidate_count': len(ids), 'query_count': len(rows),
            'summary': summary, 'primary_comparisons': comparisons, 'rows': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'score'))
    args = parser.parse_args()
    _, queries, labels = read_sources()
    frozen = plan(queries, labels)
    OUT.mkdir(exist_ok=True)
    if args.command == 'freeze':
        with PLAN.open('x') as f:
            json.dump(frozen, f, indent=2)
        print(f'Frozen {len(frozen["query_ids"])} new proof states')
    else:
        if frozen != json.loads(PLAN.read_text()) or RESULT.exists():
            raise ValueError('Frozen plan changed or existing result')
        result = evaluate(frozen, queries, labels)
        with RESULT.open('x') as f:
            json.dump(result, f, indent=2)
        print(json.dumps({key: value for key, value in result.items() if key != 'rows'}, indent=2))
