"""Measure exact numeric outcomes for direct Flash and the local API on the same cases."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import os

import httpx

from deepseek_review import authorize
from combinatorial_api_eval import OUT as SOURCE

OUT=SOURCE.with_name('combinatorial_model_v1')
MODEL='deepseek-flash'
LIMIT=1024
CAP=35000
IDS=[2,3,4,10,11,12,18,19,34,35,36,42,43,44,50,51]


def run():
    OUT.mkdir(exist_ok=True)
    data=json.loads((SOURCE/'plan.json').read_text())
    results=json.loads((SOURCE/'results.json').read_text())
    assert results['plan_sha256']==hashlib.sha256((SOURCE/'plan.json').read_bytes()).hexdigest()
    cases=[data['cases'][i] for i in IDS]
    plan={'ids':IDS,'model':MODEL,'max_output':LIMIT,'cap_usd':CAP/1e6,
          'source_plan_sha256':results['plan_sha256'],
          'protocol':'Fixed eight assignment and eight flow cases from the independently scored API benchmark at intermediate sizes. Retain all cases, including zero optima. One Flash non-thinking request per case, no tools or retries. Compare the exact scalar objective with the verified local API answer on identical input. Use existing API results at zero incremental model cost. Invalid, truncated and incorrect responses count as failures. Synthetic numerical algorithm instances, not a code-generation benchmark.'}
    with (OUT/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
    lock=threading.Lock()
    ledger=OUT/'events.jsonl'
    costs={};stop=threading.Event()
    def append(r):
        with ledger.open('a') as f:f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno())
    def price(p,c,hit=0):return (300*(p-hit)+6*hit+1200*c+999)//1000
    def solve(item):
        i,task=item
        question=('Find the minimum total assignment cost, assigning each row to a distinct column. Use zero-based indexing.' if task['family']=='minimum_assignment' else 'Find the maximum integer flow from source to sink in this directed network. Each edge is [tail,head,capacity]; parallel edges are separate.')
        payload={'model':MODEL,'thinking':{'type':'disabled'},'max_tokens':LIMIT,'response_format':{'type':'json_object'},
                 'messages':[{'role':'system','content':'Solve this algorithmic problem. Return only JSON {"value": integer} with the exact objective. No tools.'},
                             {'role':'user','content':question+' '+json.dumps(task,separators=(',',':'))}]}
        reserve=price(len(json.dumps(payload).encode())+128,LIMIT)
        with lock:
            if stop.is_set() or sum(costs.values())+reserve>CAP:raise RuntimeError('Provider unavailable or cap reached')
            costs[i]=reserve
            append({'id':i,'event':'reserved','micro_usd':reserve})
        row={'id':i,'family':task['family'],'expected':results['rows'][i]['expected'],'api_correct':results['rows'][i]['match'],'model_correct':False,'micro_usd':reserve}
        try:
            with httpx.Client(auth=authorize,timeout=60,trust_env=False) as client:
                r=client.post('https://api.deepseek.com/chat/completions',json=payload)
            if r.status_code!=200:
                row['http_status']=r.status_code
                if r.status_code in (401,402,403,429):stop.set()
            else:
                d=r.json();u=d['usage'];choice=d['choices'][0]
                row.update(model=d['model'],finish=choice['finish_reason'],micro_usd=price(u['prompt_tokens'],u['completion_tokens'],u.get('prompt_cache_hit_tokens',0)))
                if d['model']==MODEL and choice['finish_reason']=='stop':
                    value=json.loads(choice['message']['content'])['value']
                    row['value']=value
                    row['model_correct']=type(value) is int and value==row['expected']
        except (httpx.HTTPError,ValueError,KeyError,TypeError) as e:row['error']=type(e).__name__
        with lock:
            costs[i]=row['micro_usd'];append({'event':'response',**row})
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(solve,zip(IDS,cases)))
    if any('http_status' in r for r in rows):raise RuntimeError('Provider HTTP error; preserve ledger')
    summary={a:sum(r[a] for r in rows) for a in ('model_correct','api_correct')}
    report={'summary':summary,'count':len(rows),'estimated_peak_usd':sum(costs.values())/1e6,'rows':rows}
    with (OUT/'results.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__':run()
