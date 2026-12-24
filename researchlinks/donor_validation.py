"""Frozen math/CS citation-transfer proxy on independently selected live donor expansion."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import httpx
import numpy as np
from donor_expansion import OUT as EXPANSION, PAPERS, VECTORS, database, settings, abstract_from, hash_text
from embed_query import QueryEncoder, RETRIEVAL_PREFIX
from fresh_index import digest_file
from significance import paired
from supabase_coverage_audit import page_ids

ROOT=Path(__file__).resolve().parent;OUT=EXPANSION/'validation';PLAN=OUT/'plan.json';PACKETS=OUT/'packets.json';KEY=OUT/'key.json';BASE=OUT/'baseline.json';RESULT=OUT/'results.json'


def order(ids,salt):return sorted(ids,key=lambda p:hash_text(salt+':'+p))


def candidate_sources(client,api_key,field,cohort,domain,donors):
    cached=OUT/'citations';cached.mkdir(exist_ok=True);path=cached/f'{field}-{cohort}-{domain}.json'
    if path.exists():return json.loads(path.read_text())
    if not donors:return []
    r=client.get('https://api.openalex.org/works',params={'api_key':api_key,'filter':f'primary_topic.field.id:{field},cites:{"|".join(donors)},has_abstract:true,is_retracted:false,from_publication_date:2015-01-01,to_publication_date:2026-06-01',
                'per_page':100,'select':'id,title,abstract_inverted_index,referenced_works,primary_topic,publication_year,doi,best_oa_location'})
    if r.status_code!=200:raise RuntimeError(f'OpenAlex citation query HTTP {r.status_code}')
    rows=r.json()['results'];path.write_text(json.dumps(rows,ensure_ascii=False));return rows


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() or PACKETS.exists() or KEY.exists():raise FileExistsError('Benchmark already frozen')
    staged=[json.loads(x) for x in PAPERS.read_text().splitlines()];new={r['paper']['paper_id']:r['paper']['domain'] for r in staged}
    db=database();live=page_ids(db,'papers','paper_id,domain');embedded={r['paper_id'] for r in page_ids(db,'embeddings',filters={'vector_abstract':'not.is.null'})};old={r['paper_id']:r['domain'] for r in live if r['paper_id'] in embedded}
    if set(old)&set(new):raise RuntimeError('Baseline already contains expansion vectors')
    domains=sorted(set(new.values()));groups={cohort:{d:order([pid for pid,value in mapping.items() if value==d],f'frontier-citation-{cohort}-v1')[:10] for d in domains} for cohort,mapping in [('new',new),('old',old)]}
    selection={};packets=[];keys=[];used=set();api_key=settings()['OPENALEX_API_KEY']
    with httpx.Client(timeout=30,follow_redirects=False) as client:
        for field,target in [(26,'mathematics'),(17,'computer_science')]:
            candidates={}
            for cohort,by_domain in groups.items():
                for domain,donors in by_domain.items():
                    for work in candidate_sources(client,api_key,field,cohort,domain,donors):
                        candidates[work['id']]=work
                    time.sleep(.1)
            eligible=defaultdict(list)
            for wid,work in candidates.items():
                pid=wid.rsplit('/',1)[-1];abstract=abstract_from(work.get('abstract_inverted_index'))
                if not abstract or len(abstract)<100 or pid in used or pid in old or pid in new:continue
                refs={r.rsplit('/',1)[-1] for r in work.get('referenced_works',[])}
                old_targets={r for r in refs if r in old and old[r] and (target!='computer_science' or old[r]!='ai_ml')}
                new_targets={r for r in refs if r in new and new[r] and (target!='computer_science' or new[r]!='ai_ml')}
                if not old_targets and not new_targets:continue
                cohort='new_citing' if new_targets else 'old_only'
                eligible[cohort].append((pid,work,abstract,old_targets,new_targets))
            for cohort in ('new_citing','old_only'):
                pool=sorted(eligible[cohort],key=lambda x:hash_text(f'frontier-citation-source-v1:{x[0]}'))[:20]
                selection[f'{target}/{cohort}']=len(pool)
                for pid,work,abstract,old_targets,new_targets in pool:
                    used.add(pid);packets.append({'query_id':pid,'target_discipline':target,'cohort':cohort,'problem':abstract,'title':work['title']})
                    keys.append({'query_id':pid,'old_positive_ids':sorted(old_targets),'new_positive_ids':sorted(new_targets)})
            print(target,{k:len(v) for k,v in eligible.items()},flush=True)
    plan={'groups':groups,'sample':selection,'count':len(packets),'old_vector_count':len(old),'new_vector_count':len(new),
          'donor_source_sha256':digest_file(PAPERS),'old_ids_sha256':hash_text('\n'.join(sorted(old))),
          'protocol':'Freeze independently acquired donors before selecting source papers. Query OpenAlex for published mathematics and CS works citing hash-selected old or new donor papers, select up to 20 new-citing and 20 old-only source works per target discipline by SHA256, no retrieval scores. Source abstract used as a query, tokenizer-bounded prefix. All in-corpus cited donors are positive-only proxies; citations do not establish method transfer or proof success. Compare exact same source queries against existing live Supabase and additive staged corpus. Primary Hit@20 across both cohorts and disciplines; stratified descriptive metrics, total coverage, MRR@100; source query bootstrap and sign flips nominal due shared citations. All selected queries retained; no new donor chosen based on target labels. The new-citing cohort is conditioned on references to additions, and is not representative of arbitrary research queries.'}
    with PLAN.open('x') as f:json.dump(plan,f,indent=2)
    with PACKETS.open('x') as f:json.dump(packets,f,indent=2,ensure_ascii=False)
    with KEY.open('x') as f:json.dump({'plan_sha256':digest_file(PLAN),'packets_sha256':digest_file(PACKETS),'answers':keys},f,indent=2)
    print('Frozen',len(packets),'source queries',selection,flush=True)


def metrics(order,positives):
    found=[j for j,pid in enumerate(order,1) if pid in positives]
    return {'mrr100':1/min(found) if found else 0,**{f'hit{k}':int(any(j<=k for j in found)) for k in (10,20,50,100)}}


def score_baseline():
    if BASE.exists():raise FileExistsError(BASE)
    plan=json.loads(PLAN.read_text());packets=json.loads(PACKETS.read_text());answers=json.loads(KEY.read_text());
    if answers['plan_sha256']!=digest_file(PLAN) or answers['packets_sha256']!=digest_file(PACKETS):raise RuntimeError('Frozen artifacts changed')
    staged=[json.loads(x)['paper'] for x in PAPERS.read_text().splitlines()]
    with np.load(VECTORS,allow_pickle=False) as z:
        new_ids=z['ids'].tolist();new_vec=z['vectors'];meta=json.loads(str(z['metadata'].item()))
    if new_ids!=[r['paper_id'] for r in staged] or meta['source_sha256']!=digest_file(PAPERS):raise RuntimeError('Staged vectors differ from manifest')
    db=database();live_ids={r['paper_id'] for r in page_ids(db,'embeddings',filters={'vector_abstract':'not.is.null'})}
    if hash_text('\n'.join(sorted(live_ids)))!=plan['old_ids_sha256']:raise RuntimeError('Live vector membership changed before baseline')
    encoder=QueryEncoder(meta['encoder']);encoder._load();tokenizer=encoder.model.tokenizer
    checkpoint=OUT/'checkpoints';checkpoint.mkdir(exist_ok=True);rows=[]
    for i,(packet,answer) in enumerate(zip(packets,answers['answers'])):
        path=checkpoint/f'{i:03d}.json'
        if path.exists():row=json.loads(path.read_text())
        else:
            # The released scientific source abstract may exceed the query limit;
            # use the same explicit token-bounded original prefix for every arm.
            full=RETRIEVAL_PREFIX+packet['problem'];tokens=tokenizer(full,return_offsets_mapping=True,add_special_tokens=True,truncation=False)['offset_mapping']
            bounded=full if len(tokens)<=512 else full[:tokens[510][1]]
            vector=encoder.encode(bounded);target=packet['target_discipline'];scope='cross' if target=='computer_science' else 'all';field='ai_ml' if scope=='cross' else None
            found=db.search_candidates(vector,scope=scope,source_field=field,exclude=[packet['query_id']],exclude_abstract=packet['problem'].strip(),limit=100)
            if found.limited:raise RuntimeError('Frozen baseline underfilled at RPC cap')
            baseline=[r['paper_id'] for r,_ in found.rows];scores=new_vec@vector
            combined=[(r['paper_id'],r['abstract'].strip(),score) for r,score in found.rows]
            combined.extend((r['paper_id'],r['abstract'].strip(),float(scores[j])) for j,r in enumerate(staged) if r['domain']!=field and r['paper_id']!=packet['query_id'] and r['abstract'].strip()!=packet['problem'].strip())
            combined.sort(key=lambda r:(-r[2],r[0]));seen=set();merged=[]
            for pid,text,_ in combined:
                if text in seen:continue
                seen.add(text);merged.append(pid)
                if len(merged)==100:break
            positives=set(answer['old_positive_ids'])|set(answer['new_positive_ids']);row={'query_id':packet['query_id'],'target_discipline':target,'cohort':packet['cohort'],'baseline':metrics(baseline,positives),'expanded_staged':metrics(merged,positives),'baseline_ids':baseline,'expanded_ids':merged,'query_text':bounded,'query_vector':vector.tolist(),'new_in_top20':sum(pid in new_ids for pid in merged[:20])}
            with path.open('x') as f:json.dump(row,f)
        if row['query_id']!=packet['query_id']:raise RuntimeError('Checkpoint mismatch')
        rows.append(row)
        if (i+1)%10==0:print(f'Baseline and staged coverage {i+1}/{len(packets)}',flush=True)
    summary={arm:{k:float(np.mean([r[arm][k] for r in rows])) for k in rows[0][arm]} for arm in ('baseline','expanded_staged')}
    with BASE.open('x') as f:json.dump({'plan_sha256':digest_file(PLAN),'summary':summary,'rows':rows},f,indent=2)
    print(json.dumps(summary,indent=2))


def score_live():
    if RESULT.exists():raise FileExistsError(RESULT)
    plan=json.loads(PLAN.read_text());baseline=json.loads(BASE.read_text());packets=json.loads(PACKETS.read_text());answers=json.loads(KEY.read_text())['answers'];db=database();rows=[]
    checkpoints=OUT/'live_checkpoints';checkpoints.mkdir(exist_ok=True)
    for i,(packet,answer,old) in enumerate(zip(packets,answers,baseline['rows'])):
        path=checkpoints/f'{i:03d}.json'
        if path.exists():row=json.loads(path.read_text())
        else:
            target=packet['target_discipline'];scope='cross' if target=='computer_science' else 'all';field='ai_ml' if scope=='cross' else None
            found=db.search_candidates(old['query_vector'],scope=scope,source_field=field,exclude=[packet['query_id']],exclude_abstract=packet['problem'].strip(),limit=100)
            if found.limited:raise RuntimeError('Live expanded retrieval underfilled at RPC cap')
            live=[r['paper_id'] for r,_ in found.rows];positives=set(answer['old_positive_ids'])|set(answer['new_positive_ids']);row={k:v for k,v in old.items() if k!='query_vector'}|{'expanded_live':metrics(live,positives),'live_ids':live,'staged_live_overlap20':len(set(live[:20])&set(old['expanded_ids'][:20]))/20}
            with path.open('x') as f:json.dump(row,f)
        rows.append(row)
        if (i+1)%10==0:print(f'Live expanded verification {i+1}/{len(packets)}',flush=True)
    def summarize(values):return {arm:{k:float(np.mean([r[arm][k] for r in values])) for k in values[0][arm]} for arm in ('baseline','expanded_staged','expanded_live')}
    # Query-level inference is nominal because benchmark cited references can overlap.
    from lean_premise_holdout import paired as query_paired
    result={'plan_sha256':digest_file(PLAN),'count':len(rows),'summary':summarize(rows),'cohorts':{cohort:summarize([r for r in rows if r['cohort']==cohort]) for cohort in sorted({r['cohort'] for r in rows})},'target_disciplines':{d:summarize([r for r in rows if r['target_discipline']==d]) for d in sorted({r['target_discipline'] for r in rows})},'primary':query_paired([r['expanded_live']['hit20'] for r in rows],[r['baseline']['hit20'] for r in rows]),'mean_staged_live_overlap20':float(np.mean([r['staged_live_overlap20'] for r in rows])),'rows':rows}
    with RESULT.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('freeze','baseline','live'));a=p.parse_args();{'freeze':freeze,'baseline':score_baseline,'live':score_live}[a.command]()
