"""Blinded top-10 ChatGPT reranking on an abstract-complete CPR-eval subset.

The sample is selected solely from released-text availability and SHA256 ordering.
Prepare and commit every ranking before score exposes target positions.
"""
from collections import Counter, defaultdict
import hashlib
import json
import random
import sys

import numpy as np

from blind_llm import PLAN as CHAT_PLAN, key, snippet
from cpr_balanced import ROOT, STRATA
from significance import paired


SOURCE=ROOT/'data/CPR/official/eval'
OUT=ROOT/'data/CPR/official/chat_top10'
PLAN=OUT/'plan.json'
PACKETS=OUT/'packets.json'
KEY=OUT/'key.json'
RANKINGS=OUT/'rankings.jsonl'
RESULTS=OUT/'results.json'
BATCHES=OUT/'bge'
LETTERS='ABCDEFGHIJ'

PROTOCOL=dict(
    population='CPR official eval; five SHA256-first eligible questions per each of 26 fields (N=130).',
    eligibility='Target and at least 10 negatives in each q_side, pos_side and other stratum have verbatim released abstracts. Selection never uses retrieval scores.',
    pool='One designated target plus 10 SHA256-selected negatives per stratum: 31 candidates per question, all with released abstracts.',
    intervention="ChatGPT blindly reorders BGE-large-en-v1.5's top 10; ranks 11-31 remain fixed.",
    instruction=CHAT_PLAN['instruction'].replace('all three','all ten').replace('ABC','A-J'),
    evaluator='ChatGPT session model, single pass; shuffled titles and short excerpts only; no labels, IDs, fields, BGE scores/ranks, or rationales.',
    primary='Chat minus BGE MRR@10 over all 130 questions.',
    secondary='Hit@1. Recall@10 is invariant by design. Include every selected question, including targets outside BGE top 10.',
    inference='Paired 95% bootstrap and exact two-sided sign flips over 26 intact fields using significance.paired defaults.',
    decision_rule='No outcome exclusions, prompt changes, optional stopping, or rescoring after rankings begin.',
    limitations='Availability-selected subset of CPR eval; one designated target while other candidates are unjudged; cannot prove model-pretraining independence.',
)


def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def check(order):
    if len(order)!=10 or sorted(order)!=sorted(LETTERS):raise ValueError(order)


def papers():
    return {x['corpusid']:x for x in map(json.loads,(SOURCE/'papers.jsonl').open())}


def select():
    docs=papers(); groups=defaultdict(list)
    for row in map(json.loads,(SOURCE/'eval.jsonl').open()):
        pos=row['positive']['corpusid']
        if not docs[pos].get('abstract'):continue
        available=defaultdict(list)
        for neg in row['negatives']:
            if docs[neg['corpusid']].get('abstract'):
                available[neg['stratum']].append(neg['corpusid'])
        if not all(len(available[s])>=10 for s in STRATA):continue
        ids=[pos]
        for stratum in STRATA:
            ids.extend(sorted(available[stratum],key=lambda cid:digest(f"{row['query_id']}/{cid}"))[:10])
        groups[row['field']].append(dict(query_id=row['query_id'],field=row['field'],query=row['query'],ids=ids))
    chosen=[]
    for field in sorted(groups):
        chosen.extend(sorted(groups[field],key=lambda r:digest(r['query_id']))[:5])
    if len(chosen)!=130 or Counter(r['field'] for r in chosen)!=Counter({f:5 for f in groups}):
        raise RuntimeError('Unbalanced official sample')
    return chosen,docs


def save(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError(f'Frozen artifact changed: {path}')
    else:
        with path.open('x') as f:json.dump(value,f,indent=2)


def text(doc):return doc['title']+'. '+' '.join(doc['abstract'].split())[:2000]


def bge(items,docs):
    from embed_query import QueryEncoder
    with np.load(ROOT/'data/humboldt_abstract_index.npz',allow_pickle=False) as z:
        meta=json.loads(z['metadata'].item())
    enc=QueryEncoder(meta,device='mps'); enc._load(); model=enc.model
    outputs=[]; truncated=0
    BATCHES.mkdir(exist_ok=True)
    for j,item in enumerate(items):
        strings=['Represent this sentence for searching relevant passages: '+item['query']]+[text(docs[i]) for i in item['ids']]
        signature=key([meta['revision'],strings])
        path=BATCHES/f'{j:03d}-{signature}.npy'
        if path.exists():vec=np.load(path,allow_pickle=False)
        else:
            vec=model.encode(strings,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
            np.save(path,vec,allow_pickle=False)
        if vec.shape!=(32,1024) or not np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4):raise RuntimeError('Bad BGE vectors')
        truncated+=sum(len(model.tokenizer.encode(s,truncation=False,verbose=False))>model.max_seq_length for s in strings)
        outputs.append(vec[1:]@vec[0])
        if (j+1)%10==0:print(j+1,'/ 130 BGE',flush=True)
    return np.array(outputs),truncated,meta['revision']


def prepare():
    if RESULTS.exists():raise FileExistsError(RESULTS)
    OUT.mkdir(parents=True,exist_ok=True)
    items,docs=select()
    frozen=dict(protocol=PROTOCOL,items=[{k:r[k] for k in ('query_id','field','ids')} for r in items],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE/'eval.jsonl',SOURCE/'papers.jsonl')})
    save(PLAN,frozen)
    scores,truncated,revision=bge(items,docs)
    rng=random.Random(12022027); cards=[];answers=[]
    for item,values in zip(items,scores):
        ordered=sorted(item['ids'],key=lambda cid:(-values[item['ids'].index(cid)],cid))
        shown=ordered[:10];rng.shuffle(shown)
        cards.append(dict(question=item['query'][:245],options=[docs[c]['title']+' | '+snippet(docs[c]['abstract']) for c in shown]))
        answers.append(dict(query_id=item['query_id'],field=item['field'],shown=shown,ordered=ordered))
    save(PACKETS,dict(cards=cards,hash=key(cards)))
    save(KEY,dict(answers=answers,truncated=truncated,revision=revision,hash=key([frozen,cards,answers])))
    print('Prepared',len(cards),'official-eval packets; BGE truncated inputs',truncated)


def cards():
    x=json.loads(PACKETS.read_text())
    if len(x['cards'])!=130 or x['hash']!=key(x['cards']):raise RuntimeError('Packet integrity failure')
    return x['cards']


def choices():
    out=[]
    if not RANKINGS.exists():return out
    for i,line in enumerate(RANKINGS.read_text().splitlines()):
        x=json.loads(line)
        if x.get('index')!=i:raise RuntimeError('Non-contiguous rankings')
        check(x.get('order'));out.append(x['order'])
    return out


def batch(start,orders):
    packets=cards();old=choices()
    if start!=len(old) or start+len(orders)>len(packets):raise ValueError('Batch mismatch')
    for order in orders:check(order)
    if orders:
        with RANKINGS.open('a') as f:
            for i,order in enumerate(orders,start):print(json.dumps(dict(index=i,order=order)),file=f)
    done=len(old)+len(orders)
    if done==130:return score()
    for i,card in enumerate(packets[done:done+4],done):print(i,card['question'],*[f'{c} {o}' for c,o in zip(LETTERS,card['options'])],sep='\n')


def score():
    if RESULTS.exists():raise FileExistsError(RESULTS)
    frozen=json.loads(PLAN.read_text());packets=cards();secret=json.loads(KEY.read_text());orders=choices()
    if len(orders)!=130:raise RuntimeError('Commit all rankings before scoring')
    if secret['hash']!=key([frozen,packets,secret['answers']]):raise RuntimeError('Key integrity failure')
    rows=[]
    for item,answer,order in zip(frozen['items'],secret['answers'],orders):
        target=item['ids'][0];ranked=[answer['shown'][LETTERS.index(c)] for c in order]+answer['ordered'][10:]
        rows.append(dict(query_id=item['query_id'],field=item['field'],bge=answer['ordered'].index(target)+1,chat=ranked.index(target)+1))
    fields=[r['field'] for r in rows]
    value=lambda r,m:1/r[m] if r[m]<=10 else 0
    mrr=paired([value(r,'chat') for r in rows],[value(r,'bge') for r in rows],fields)
    hit1=paired([r['chat']==1 for r in rows],[r['bge']==1 for r in rows],fields)
    result=dict(protocol=PROTOCOL,primary_mrr10=mrr,hit1=hit1,
                counts={m:{f'hit@{n}':sum(r[m]<=n for r in rows) for n in (1,5,10)} for m in ('bge','chat')},
                gains=sum(r['chat']<r['bge'] for r in rows),losses=sum(r['chat']>r['bge'] for r in rows),
                unchanged=sum(r['chat']==r['bge'] for r in rows),rows=rows)
    with RESULTS.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','rows')},indent=2))


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='batch':batch(int(sys.argv[2]),sys.argv[3:])
    elif cmd=='score':score()
    else:raise SystemExit('Use prepare, batch START [ORDERS...], or score')
