"""Frozen live-domain co-citation diagnostic of adding Pass 1–3 to LLM ranking."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np
from dotenv import dotenv_values

from deepseek_review import authorize
from fresh_index import digest_file
from reranking import CachedReranker, DeepSeekReranker
from scientific_embed import key
from significance import paired
from supabase_humboldt import SupabaseHumboldt

ROOT=Path(__file__).resolve().parent
PUZZLE=ROOT.parent/'Puzzle'
OUT=ROOT/'data/supabase/pass_rerank_cocitation'
PLAN=OUT/'plan.json';PACKETS=OUT/'packets.json';KEY=OUT/'key.json';RESULT=OUT/'results.json'
MODEL='deepseek-v4-pro';MAX_OUTPUT=512;BUDGET=2_000_000
PASS_FIELDS={'pass_1':('methods','results','limitations'),
             'pass_2':('causal_summary','mechanism_types','constraints'),
             'pass_3':('mechanism_family','structural_principle','system_dynamics')}


def select_plan():
    pair_path=PUZZLE/'raw_cocit_pairs.json';vector_path=PUZZLE/'raw_cocit_vectors.npz';prior_path=PUZZLE/'cocitation_weight_sweep_results.json'
    pairs=json.loads(pair_path.read_text());prior=json.loads(prior_path.read_text())
    with np.load(vector_path,allow_pickle=False) as vectors: ids=set(vectors['ids'].tolist())
    usable=[r for r in pairs if r['id'] in ids and any(pid in ids for pid in r['positives'])]
    previous={r['id'] for r in usable[:prior['n_queries']]}
    grouped=defaultdict(list)
    for row in usable:
        if row['id'] not in previous:grouped[row['domain']].append(row['id'])
    chosen=[]
    for domain,pids in sorted(grouped.items()):
        chosen.extend({'id':pid,'domain':domain} for pid in sorted(pids,key=lambda pid:hashlib.sha256(('humboldt-pass-eval-v1:'+pid).encode()).hexdigest())[:4])
    return {'inputs':{p.name:digest_file(p) for p in (pair_path,vector_path,prior_path)},'prior_query_count':len(previous),
            'items':chosen,'model':MODEL,'prompt_version':'transfer-v2-blinded/deepseek-chat-none-512',
            'protocol':'Select four source queries per available domain by fixed SHA256 ordering from earlier cached eligible co-citation sources, '
            'excluding the 200 source query IDs used in the earlier tuning sweep. Live Supabase stored abstract vector selects ten cross-domain '
            'documents with self and exact abstract duplicates excluded. Source abstract and candidate abstracts first 1200 characters; '
            'same blinded candidates, same DeepSeek Pro non-thinking adapter. Compare abstracts alone with the same abstracts plus bounded '
            'stored model-derived P1 methods/results/limitations, P2 causal summary/mechanism types/constraints, and P3 family/structural principle/dynamics. '
            'Model-derived fields labeled unverified in the text, each max 180 characters. All selected queries, including those with no judged '
            'positive in the shortlist, included. Primary MRR@10 difference pass-enriched minus abstract-only; secondary comparisons against '
            'BGE, Hit@1, recall within shortlist. Paired domain bootstrap and exact domain sign-flips. Co-citation positives are historical proxies, '
            'not direct technical-transfer judgments; positive-only labels and possible overlapping target IDs. No ranking-based exclusions or tuning. '
            'Unchanged-input retry for invalid provider response. Peak cost estimate cap $2; valid decisions cached.'}


def provider_candidates(row,arm):
    result=[]
    for candidate in row['candidates']:
        text=candidate['abstract']
        if arm=='pass_enriched':
            fields=candidate['pass_context']
            if fields:text+='\nStored model-derived extractions (unverified; check against the abstract):\n'+fields
        result.append({'id':candidate['id'],'title':candidate['title'],'abstract':text})
    return result


def pass_text(structured):
    lines=[]
    for table,names in PASS_FIELDS.items():
        entry=structured['passes'].get(table)
        if not entry:continue
        for name in names:
            value=entry['extraction'].get(name)
            if isinstance(value,list):value=', '.join(map(str,value))
            if value is not None and str(value).strip():lines.append(f'{table}.{name}: {str(value).strip()[:180]}')
    return '\n'.join(lines)


def prepare(plan):
    env=dotenv_values(PUZZLE/'.env',interpolate=False)
    store=SupabaseHumboldt(env.get('SUPABASE_URL',''),env.get('SUPABASE_SERVICE_KEY',''))
    labels={row['id']:row['positives'] for row in json.loads((PUZZLE/'raw_cocit_pairs.json').read_text())}
    cards=[];answers=[];checkpoint=OUT/'packet_checkpoints';checkpoint.mkdir(exist_ok=True)
    for i,item in enumerate(plan['items']):
        path=checkpoint/f'{i:03d}.json'
        if path.exists():
            record=json.loads(path.read_text())
            if record['source_id']!=item['id'] or record['plan_hash']!=key(plan):raise RuntimeError('Frozen checkpoint mismatch')
        else:
            source=store.paper(item['id']);vector=store.stored_vector(item['id'])
            if source is None or vector is None or source.get('domain')!=item['domain'] or not source.get('abstract'):
                raise RuntimeError(f'Frozen source {item["id"]} no longer eligible')
            found=store.search_candidates(vector,scope='cross',source_field=item['domain'],exclude=[item['id']],
                                          exclude_abstract=source['abstract'].strip(),limit=10)
            if len(found.rows)!=10:raise RuntimeError('Incomplete live shortlist; frozen query retained')
            ids=[row['paper_id'] for row,_ in found.rows];passes=store.structured_passes(ids)
            card={'query':source['abstract'][:1200],'candidates':[{'id':f'P{j:02d}', 'title':row.get('title') or '',
                    'abstract':row['abstract'][:1200],'pass_context':pass_text(passes[row['paper_id']])}
                    for j,(row,_) in enumerate(found.rows)]}
            record={'source_id':item['id'],'plan_hash':key(plan),'card':card,'candidate_ids':ids,
                    'positive_labels':[f'P{j:02d}' for j,pid in enumerate(ids) if pid in labels[item['id']]],
                    'coverage':{table:sum(table in v['passes'] for v in passes.values()) for table in PASS_FIELDS}}
            with path.open('x') as f:json.dump(record,f,indent=2,ensure_ascii=False)
        cards.append(record['card']);answers.append({k:record[k] for k in ('source_id','candidate_ids','positive_labels','coverage')})
        if (i+1)%10==0:print(f'Prepared {i+1}/{len(plan["items"])} live blinded shortlists',flush=True)
    with PACKETS.open('x') as f:json.dump(cards,f,indent=2,ensure_ascii=False)
    with KEY.open('x') as f:json.dump({'plan_hash':key(plan),'packets_hash':digest_file(PACKETS),'answers':answers},f,indent=2)


def append(path,row):
    with path.open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())


def cost(input_tokens,output_tokens):return int(np.ceil(input_tokens*1.32+output_tokens*3.96))


def collect(plan,packets,budget_limit=BUDGET):
    signature=key([plan,digest_file(PACKETS)]);log=OUT/'events.jsonl';last={};done={}
    if log.exists():
        for row in map(json.loads,log.read_text().splitlines()):
            if row['signature']!=signature:raise RuntimeError('Frozen requests changed')
            last[row['attempt']]=row['cost_microdollars']
            if 'order' in row:done[(row['index'],row['arm'])]=row
    pending=[(i,arm) for i in range(len(packets)) for arm in ('abstract','pass_enriched') if (i,arm) not in done]
    print(f'{len(done)}/{2*len(packets)} rankings committed',flush=True)
    with httpx.Client(auth=authorize,timeout=60,follow_redirects=False,trust_env=False) as client:
        adapter=DeepSeekReranker(MODEL,client=client,max_output_tokens=MAX_OUTPUT,reasoning_effort='none')
        if adapter.prompt_version!=plan['prompt_version']:raise RuntimeError('Adapter changed')
        cached=CachedReranker(adapter,OUT/'cache')
        for offset in range(0,len(pending),4):
            events=[]
            for i,arm in pending[offset:offset+4]:
                row=packets[i];_,payload=adapter.request(row['query'],provider_candidates(row,arm))
                reserve=cost(len(json.dumps(payload,ensure_ascii=False).encode())+128,MAX_OUTPUT)
                if sum(last.values())+reserve>budget_limit:raise RuntimeError('Estimated budget reached; progress saved')
                event={'signature':signature,'attempt':len(last),'index':i,'arm':arm,'cost_microdollars':reserve}
                last[event['attempt']]=reserve;append(log,event);events.append(event)
            def work(event):
                row=packets[event['index']];start=perf_counter()
                try:
                    decision=cached.rerank(row['query'],provider_candidates(row,event['arm']))
                    return event|{'order':list(decision.ordered_ids),'cost_microdollars':0 if decision.cache_hit else cost(decision.input_tokens,decision.output_tokens),
                                  'input_tokens':decision.input_tokens,'output_tokens':decision.output_tokens,'cache_hit':decision.cache_hit,
                                  'latency_ms':(perf_counter()-start)*1000}
                except Exception as exc:
                    return event|{'error':type(exc).__name__,'validation_reason':getattr(exc,'reason',None),
                                  'http_status':getattr(exc,'status_code',getattr(getattr(exc,'response',None),'status_code',None)),
                                  'latency_ms':(perf_counter()-start)*1000}
            with ThreadPoolExecutor(max_workers=len(events)) as pool:results=list(pool.map(work,events))
            for row in results:
                append(log,row);last[row['attempt']]=row['cost_microdollars']
                if 'order' in row:done[(row['index'],row['arm'])]=row
            blocked=[row for row in results if row.get('http_status') in (401,402,403,429)]
            if blocked:raise RuntimeError(f'Provider unavailable (HTTP {blocked[0]["http_status"]}); saved progress before further calls')
            if len(done)%12<4 or any('error' in row for row in results):
                print(f'{len(done)}/{2*len(packets)} valid; estimated ${sum(last.values())/1e6:.4f}',flush=True)
    if len(done)!=2*len(packets):raise RuntimeError('Incomplete provider rankings; resume unchanged inputs')
    return done,sum(last.values())/1e6


def score(plan,packets,done,estimated_cost):
    saved=json.loads(KEY.read_text())
    if saved['plan_hash']!=key(plan) or saved['packets_hash']!=digest_file(PACKETS):raise RuntimeError('Frozen key mismatch')
    rows=[]
    for i,(item,card,answer) in enumerate(zip(plan['items'],packets,saved['answers'])):
        positive=set(answer['positive_labels']);baseline=[r['id'] for r in card['candidates']]
        rankings={'bge':baseline,**{arm:done[(i,arm)]['order'] for arm in ('abstract','pass_enriched')}}
        ranks={}
        for arm,order in rankings.items():
            if sorted(order)!=sorted(baseline):raise ValueError('Invalid ranking permutation')
            ranks[arm]=next((j for j,pid in enumerate(order,1) if pid in positive),None)
        rows.append({'query_id':item['id'],'domain':item['domain'],'ranks':ranks,'pass_coverage':answer['coverage']})
    fields=[row['domain'] for row in rows]
    values={arm:[1/r['ranks'][arm] if r['ranks'][arm] else 0 for r in rows] for arm in ('bge','abstract','pass_enriched')}
    return {'plan_hash':key(plan),'queries':len(rows),'estimated_peak_usd':estimated_cost,
            'mrr10':{arm:float(np.mean(v)) for arm,v in values.items()},
            'hit1':{arm:sum(r['ranks'][arm]==1 for r in rows) for arm in values},
            'hit10':sum(r['ranks']['bge'] is not None for r in rows),
            'primary_pass_vs_abstract':paired(values['pass_enriched'],values['abstract'],fields),
            'secondary_pass_vs_bge':paired(values['pass_enriched'],values['bge'],fields),
            'secondary_abstract_vs_bge':paired(values['abstract'],values['bge'],fields),'rows':rows}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','run'));parser.add_argument('--additional-budget-usd',type=float,default=0);args=parser.parse_args()
    if not 0<=args.additional_budget_usd<=2:raise ValueError('Invalid supplemental budget')
    OUT.mkdir(parents=True,exist_ok=True);plan=select_plan()
    if PLAN.exists():
        if json.loads(PLAN.read_text())!=plan:raise RuntimeError('Frozen plan changed')
    else:
        with PLAN.open('x') as f:json.dump(plan,f,indent=2)
    if args.command=='prepare':
        if PACKETS.exists() or KEY.exists():raise FileExistsError('Frozen packets already prepared')
        prepare(plan)
    else:
        if RESULT.exists():raise FileExistsError(RESULT)
        packets=json.loads(PACKETS.read_text())
        with (OUT/'run.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            budget_limit=BUDGET+round(args.additional_budget_usd*1e6)
            if args.additional_budget_usd:
                append(OUT/'budget_supplements.jsonl', {'plan_hash':key(plan),'additional_budget_usd':args.additional_budget_usd,'cumulative_cap_microdollars':budget_limit,'basis':'User reported $2 new DeepSeek credits; reserve part for further live validation. Frozen relevance protocol unchanged.'})
            decisions,spend=collect(plan,packets,budget_limit);result=score(plan,packets,decisions,spend)
            with RESULT.open('x') as f:json.dump(result,f,indent=2)
            print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
