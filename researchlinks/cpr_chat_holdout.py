"""Blinded cross-dataset replication. Prepare, commit rankings, then score."""
from blind_llm import PLAN, snippet, check, inputs, key, project_test
from cpr_transfer_split import DATA,load,split,members,norm,digest
from cpr_balanced import STRATA
from collections import defaultdict
import json,random,sys
import cpr_replication as base
OUT=DATA/'chat_holdout'
PROTOCOL=dict(sample='Up to four disjoint unused CPR train questions per field, one negative per stratum. No outcome exclusions.',
 primary='Chat minus BGE MRR. Paired question bootstrap 20000, two-sided 200000 swaps, seed 20261221, alpha .05. Top1 descriptive.',
 instruction=PLAN['instruction'],model='Session chat model. BGE-large-en-v1.5 with Scholar query prefix, title newline abstract. Reorder top three only.')
def select(rows, docs):
    prior=json.loads((DATA/'tfidf_subset_dev_results.json').read_text())
    blocked=set(prior['dev_ids']+prior['reserved_ids'])|{r['query_id'] for group in split(rows,docs) for r in group}
    blocked.update(r['query_id'] for r in json.loads((DATA/'replication/plan.json').read_text())['items'])
    used=set().union(*(members(rows[q]) for q in blocked))
    queries={norm(rows[q]['query']) for q in blocked}
    abstracts={norm(docs[i][1]) for i in used if i in docs}
    scholar,papers=inputs('scholar')
    queries.update(map(norm,scholar.values()))
    abstracts.update(norm(v[1]) for v in papers.values())
    titles={norm(docs[i][0]) for i in used if i in docs}|{norm(v[0]) for v in papers.values()}
    pools=defaultdict(list)
    for q,r in rows.items():
        if members(r)&used or not norm(r['query']) or norm(r['query']) in queries:
            continue
        if any(norm(docs[i][1]) in abstracts for i in members(r) if i in docs):
            continue
        pos=r['positive']['corpusid']
        groups=defaultdict(list)
        for n in r['negatives']:
            if n['corpusid'] in docs:
                groups[n['stratum']].append(n['corpusid'])
        if pos not in docs or not all(groups[g] for g in STRATA):
            continue
        ids=[pos]+[min(groups[g],key=lambda i:digest(f'{q}/{i}')) for g in STRATA]
        if len(set(ids+[r['q_corpusid']]))!=5 or len({norm(docs[i][1]) for i in ids})!=4:
            continue
        pools[r['field']].append(dict(query_id=q,field=r['field'],ids=ids))
    chosen=[]
    for field in sorted(pools,key=lambda f:(len(pools[f]),f)):
        count=0
        for item in sorted(pools[field],key=lambda r:digest(r['query_id'])):
            row=rows[item['query_id']]
            q=norm(row['query'])
            ids=members(row)
            bodies={norm(docs[i][1]) for i in ids if i in docs}
            names={norm(docs[i][0]) for i in ids if i in docs}
            if names&titles or ids&used or q in queries or bodies&abstracts:
                continue
            titles.update(names)
            chosen.append(item)
            queries.add(q)
            used.update(ids)
            abstracts.update(bodies)
            count+=1
            if count==4:
                break
    return chosen

def prepare():
    rows,docs=load()
    items=select(rows,docs)
    OUT.mkdir(exist_ok=True)
    print(len(items),len(set(i['field'] for i in items)),flush=True)
    plan=dict(protocol=PROTOCOL,items=items)
    save('plan',plan)
    base.DIR=OUT
    strings=[]
    for r in items:
        strings.append('Represent this sentence for searching relevant passages: '+rows[r['query_id']]['query'])
        strings.extend('\n'.join(docs[i]) for i in r['ids'])
    sims,truncated=base.baseline(strings)
    cards=[]; answers=[]
    rng=random.Random(11702026)
    for r,sim in zip(items,sims):
        ids=r['ids']
        ordered=sorted(ids,key=lambda p:(-sim[ids.index(p)],p))
        shown=ordered[:3]
        rng.shuffle(shown)
        cards.append(dict(question=rows[r['query_id']]['query'][:245],options=[docs[p][0]+' | '+snippet(docs[p][1]) for p in shown]))
        answers.append(dict(ordered=ordered,shown=shown))
    save('packets',cards)
    save('key',dict(answers=answers,truncated=truncated,hash=key([plan,cards,answers])))

def save(name,obj):
    path=OUT/(name+'.json')
    if path.exists():
        if json.loads(path.read_text())!=obj: raise ValueError('Changed '+name)
    else:
        with path.open('x') as f:json.dump(obj,f,indent=2)

def read(name):return json.loads((OUT/(name+'.json')).read_text())

if __name__=='__main__' and sys.argv[1]=='prepare':prepare()

def score(cards,choices):
    plan=read('plan')
    data=read('key')
    answers=data['answers']
    assert data['hash']==key([plan,cards,answers]) and plan['protocol']==PROTOCOL
    assert len(cards)==len(choices)==len(plan['items'])==len(answers)==91
    rows=[]
    for item,a,c in zip(plan['items'],answers,choices):
        check(c)
        target=item['ids'][0]
        ordered=a['ordered']
        assert set(ordered)==set(item['ids']) and sorted(a['shown'])==sorted(ordered[:3])
        ranked=[a['shown']['ABC'.index(x)] for x in c]+ordered[3:]
        rows.append(dict(query=item['query_id'],field=item['field'],chat=ranked.index(target)+1,bge=ordered.index(target)+1))
    result=project_test(*[[1/r[m] for r in rows] for m in ('chat','bge')])
    summary=dict(primary=result,top1={m:sum(r[m]==1 for r in rows) for m in ('chat','bge')},
                 eligible=sum(r['bge']<=3 for r in rows),truncated=data['truncated'],
                 gains=sum(r['chat']<r['bge'] for r in rows),losses=sum(r['chat']>r['bge'] for r in rows))
    from significance import paired
    summary['field_sensitivity']=paired([1/r['chat'] for r in rows],[1/r['bge'] for r in rows],[r['field'] for r in rows])
    save('results',dict(**summary,rows=rows))
    print(summary)

def batch(start,orders):
    cards=read('packets')
    path=OUT/'rankings.txt'
    choices=path.read_text().split() if path.exists() else []
    if start!=len(choices) or start+len(orders)>len(cards):raise ValueError('Batch mismatch')
    for c in orders:check(c)
    if orders:
        with path.open('a') as f:print(*orders,file=f)
    choices+=orders
    if len(choices)==len(cards):return score(cards,choices)
    for i,r in enumerate(cards[len(choices):len(choices)+12],len(choices)):
        print(i,r['question'],*r['options'],sep='\n')

if __name__=='__main__' and sys.argv[1]=='batch':batch(int(sys.argv[2]),sys.argv[3:])
