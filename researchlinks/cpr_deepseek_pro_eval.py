"""Evaluate the actual DeepSeek Pro adapter on the preserved official CPR packets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from cpr_chat_official import OUT as SOURCE, cards, LETTERS
from deepseek_review import authorize
from fresh_index import digest_file
from reranking import DeepSeekReranker, CachedReranker
from scientific_embed import key
from significance import paired

OUT=SOURCE.parent/'deepseek_pro_top10'
MODEL='deepseek-v4-pro'
LIMIT_MICRODOLLARS=2_000_000
MAX_OUTPUT=2048


def candidates(card):
    return [{'id':label,'title':option.partition(' | ')[0],'abstract':option.partition(' | ')[2]}
            for label,option in zip(LETTERS,card['options'])]


def freeze(adapter, packets):
    return {'model':MODEL,'prompt_version':adapter.prompt_version,'input_sha256':digest_file(SOURCE/'packets.json'),
            'key_sha256':digest_file(SOURCE/'key.json'),'prior_results_sha256':digest_file(SOURCE/'results.json'),
            'requests_sha256':key([adapter.request(p['question'],candidates(p))[1] for p in packets]),
            'count':len(packets),'protocol':'Replicate the 130 official CPR blinded top-ten intervention with the explicitly configured DeepSeek Pro '
            'production adapter, same titles, excerpts and truncated questions, independently reshuffled with opaque labels. No tools, '
            'no labels, ranks or answer keys sent. All 130 questions retained; MRR@10 primary, Hit@1 secondary; field bootstrap and '
            'two-sided exact field sign flips. Previously recorded BGE and session ChatGPT results preserved. No prompt tuning, '
            'outcome exclusions or optional stopping. Network or validation failures may be retried with unchanged inputs; '
            'only the first valid decision is scored. Peak USD per million uncached input 1.32 and output 3.96; price snapshot '
            '2026-12-23, cap $2 estimated, no cache savings assumed.'}


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())


def microcost(prompt_tokens, output_tokens):
    return int(np.ceil(prompt_tokens*1.32+output_tokens*3.96))


def collect(adapter, packets, plan):
    log=OUT/'events.jsonl'
    previous=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    signature=key(plan)
    attempts={}; done={}
    for row in previous:
        if row['signature']!=signature:raise ValueError('Frozen plan changed during replay')
        attempts[row['attempt']]=row['estimated_microdollars']
        if 'order' in row:
            if row['index'] in done:raise ValueError('Duplicate committed ranking')
            if sorted(row['order'])!=list(LETTERS):raise ValueError('Invalid cached ranking')
            done[row['index']]=row
    cached=CachedReranker(adapter,OUT/'cache')
    pending=[i for i in range(len(packets)) if i not in done]
    print(f'{len(done)}/{len(packets)} rankings committed; {len(pending)} remaining',flush=True)
    for offset in range(0,len(pending),4):
        batch=pending[offset:offset+4]
        reserved=[]
        for i in batch:
            _,payload=adapter.request(packets[i]['question'],candidates(packets[i]))
            estimate=microcost(len(json.dumps(payload,ensure_ascii=False).encode())+128,payload['max_tokens'])
            if sum(attempts.values())+estimate>LIMIT_MICRODOLLARS:
                raise RuntimeError('Estimated spending cap reached; committed decisions preserved')
            attempt=len(attempts);attempts[attempt]=estimate
            reserved.append({'signature':signature,'index':i,'attempt':attempt,'estimated_microdollars':estimate})
            append(log,reserved[-1])
        def infer(row):
            i=row['index']; packet=packets[i]; started=perf_counter()
            try:
                decision=cached.rerank(packet['question'],candidates(packet))
                estimate=0 if decision.cache_hit else microcost(decision.input_tokens,decision.output_tokens)
                return row|{'order':list(decision.ordered_ids),'estimated_microdollars':estimate,'cache_hit':decision.cache_hit,
                            'model':decision.model,'input_tokens':decision.input_tokens,'output_tokens':decision.output_tokens,
                            'latency_ms':(perf_counter()-started)*1000}
            except Exception as exc:
                return row|{'error':type(exc).__name__,'http_status':getattr(exc,'status_code',getattr(getattr(exc,'response',None),'status_code',None)),
                            'finish_reason':getattr(exc,'finish_reason',None),'validation_reason':getattr(exc,'reason',None),
                            'latency_ms':(perf_counter()-started)*1000}
        with ThreadPoolExecutor(max_workers=len(reserved)) as pool:
            results=list(pool.map(infer,reserved))
        for row in results:
            append(log,row); attempts[row['attempt']]=row['estimated_microdollars']
            if 'order' in row:done[row['index']]=row
        if any(row.get('http_status') in (401,402,403,429) for row in results):
            raise RuntimeError('Provider unavailable; committed progress retained')
        if any('error' in row for row in results):
            errors=[(row['index'],row.get('error'),row.get('http_status'),row.get('finish_reason')) for row in results if 'error' in row]
            print(f'Failed packets {errors}; remaining packets will continue',flush=True)
        print(f'{len(done)}/{len(packets)} committed, estimated peak cost ${sum(attempts.values())/1e6:.4f}',flush=True)
    if len(done)!=len(packets):
        raise RuntimeError(f"{len(packets)-len(done)} packets need unchanged-input retry; valid rankings preserved")
    return [done[i] for i in range(len(packets))],sum(attempts.values())/1e6


def score(packets, decisions, cost, plan):
    if len(decisions)!=130:raise ValueError('Incomplete benchmark')
    frozen=json.loads((SOURCE/'plan.json').read_text())
    secret=json.loads((SOURCE/'key.json').read_text())
    prior=json.loads((SOURCE/'results.json').read_text())
    if secret['hash']!=key([frozen,packets,secret['answers']]):raise ValueError('Answer key changed')
    rows=[]
    for item,answer,old,decision in zip(frozen['items'],secret['answers'],prior['rows'],decisions):
        target=item['ids'][0];ranked=[answer['shown'][LETTERS.index(c)] for c in decision['order']]+answer['ordered'][10:]
        if old['query_id']!=item['query_id'] or old['bge']!=answer['ordered'].index(target)+1:
            raise ValueError('Prior baseline mismatch')
        rows.append(old|{'deepseek_pro':ranked.index(target)+1})
    fields=[r['field'] for r in rows]
    value=lambda r,m:1/r[m] if r[m]<=10 else 0
    comparisons={b:paired([value(r,'deepseek_pro') for r in rows],[value(r,b) for r in rows],fields) for b in ('bge','chat')}
    return {'plan':plan,'comparisons_mrr10':comparisons,'hit1':{m:sum(r[m]==1 for r in rows) for m in ('bge','chat','deepseek_pro')},
            'estimated_peak_usd':cost,'latency_ms':{f'p{q}':float(np.percentile([r['latency_ms'] for r in decisions],q)) for q in (50,95,99)},'rows':rows}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--nonthinking',action='store_true');args=parser.parse_args()
    if args.nonthinking:
        OUT=SOURCE.parent/'deepseek_pro_nonthinking_top10'
        MAX_OUTPUT=512
    packets=cards()
    with httpx.Client(auth=authorize,timeout=90,follow_redirects=False,trust_env=False) as client:
        adapter=DeepSeekReranker(MODEL,client=client,max_output_tokens=MAX_OUTPUT,reasoning_effort="none" if args.nonthinking else "low")
        plan=freeze(adapter,packets);OUT.mkdir(exist_ok=True);plan_path=OUT/'plan.json';result_path=OUT/'results.json'
        if plan_path.exists():
            if json.loads(plan_path.read_text())!=plan:raise ValueError('Frozen experiment changed')
        else:
            with plan_path.open('x') as f:json.dump(plan,f,indent=2)
        if args.run:
            if result_path.exists():raise FileExistsError(result_path)
            with (OUT/'run.lock').open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                decisions,cost=collect(adapter,packets,plan);result=score(packets,decisions,cost,plan)
                with result_path.open('x') as f:json.dump(result,f,indent=2)
                print(json.dumps({k:v for k,v in result.items() if k not in ('rows','plan')},indent=2))
        else:print(f'Frozen {len(packets)} public packets; peak estimate cap ${LIMIT_MICRODOLLARS/1e6:.2f}')
