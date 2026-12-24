"""Stable query and candidate order. No author rationales or labels go to the models."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent/'data'
ROOT=BASE/'scientific'
ROOT.mkdir(exist_ok=True)
SCH=BASE/'ScholarCatalyst'


def inputs(task):
    if task=='cpr':
        items=json.loads((BASE/'CPR/replication/plan.json').read_text())['items']
        with (BASE/'CPR/train.jsonl').open() as f:
            queries={r['query_id']:r['query'] for r in map(json.loads,f)}
        questions={r['query_id']:queries[r['query_id']] for r in items}
        ids=[i for r in items for i in r['ids']]
        needed=set(ids)
        with (BASE/'CPR/papers.jsonl').open() as f:
            papers={r['corpusid']:(r['title'],r['abstract'].strip()) for r in map(json.loads,f) if r['corpusid'] in needed}
        assert len(questions)==296 and len(papers)==len(ids)==1184
    elif task=='scholar':
        blocked=set(json.loads((SCH/'probe_manifest.json').read_text())['dev_ids'])
        with (SCH/'core_query.jsonl').open() as f:
            items=[r for r in map(json.loads,f) if r['query_id'] not in blocked]
        with (SCH/'queries.jsonl').open() as f:
            queries={r['id']:r for r in map(json.loads,f)}
        questions={r['query_id']:queries[r['query_id']]['question'] for r in items}
        ids=sorted({x['id'] for r in items for x in r['positive_docs']} | {i for r in items for i in r['hard_negatives']})
        needed=set(ids)
        with (SCH/'corpus.jsonl').open() as f:
            papers={r['id']:(r['title'],r['text']) for r in map(json.loads,f) if r['id'] in needed}
        assert len(questions)==len(items)==175 and len(ids)==len(papers)
    else: raise ValueError(task)
    assert all(a and b for a,b in papers.values())
    return questions,{i:papers[i] for i in ids}
