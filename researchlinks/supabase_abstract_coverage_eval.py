"""Test abstract-only retrieval coverage for papers rejected by the extraction stage.

All additions are local and staged. Live Supabase rows are read-only.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from dotenv import dotenv_values
from fresh_index import digest_file
from embed_query import QueryEncoder
from significance import paired
from supabase_humboldt import SupabaseHumboldt

ROOT=Path(__file__).resolve().parent;PUZZLE=ROOT.parent/'Puzzle'
OUT=ROOT/'data/supabase/abstract_coverage';PLAN=OUT/'plan.json';STAGED=OUT/'staged_papers.jsonl';VECTORS=OUT/'staged_vectors.npz';RESULT=OUT/'results.json'


def sha(value):return hashlib.sha256(value.encode()).hexdigest()


def store():
    env=dotenv_values(PUZZLE/'.env',interpolate=False)
    return SupabaseHumboldt(env.get('SUPABASE_URL',''),env.get('SUPABASE_SERVICE_KEY',''))


def make_plan():
    pairs_path=PUZZLE/'raw_cocit_pairs.json';prior_path=PUZZLE/'cocitation_weight_sweep_results.json';vectors_path=PUZZLE/'raw_cocit_vectors.npz'
    prior_pass=ROOT/'data/supabase/pass_rerank_cocitation/plan.json';backlog=ROOT/'data/operations/supabase_backlog_v1.json';rejections=ROOT/'data/operations/supabase_pass1_rejection_audit.json'
    pairs=json.loads(pairs_path.read_text());prior=json.loads(prior_path.read_text())
    with np.load(vectors_path,allow_pickle=False) as archive:old_ids=set(archive['ids'].tolist())
    usable=[r for r in pairs if r['id'] in old_ids and any(pid in old_ids for pid in r['positives'])]
    used={r['id'] for r in usable[:prior['n_queries']]}|{r['id'] for r in json.loads(prior_pass.read_text())['items']}
    grouped=defaultdict(list)
    for item in usable:
        if item['id'] not in used:grouped[item['domain']].append(item['id'])
    selected=[{'id':pid,'domain':domain} for domain,pids in sorted(grouped.items())
              for pid in sorted(pids,key=lambda pid:sha('abstract-coverage-sample-v1:'+pid))[:8]]
    staged=[r['paper_id'] for r in json.loads(backlog.read_text())['rows'] if r['eligible_legacy_100_char_min']]
    return {'inputs':{p.name:digest_file(p) for p in (pairs_path,prior_path,vectors_path,prior_pass,backlog,rejections)},
            'query_items':selected,'staged_ids':sorted(staged),'protocol':'Freeze up to 8 remaining old-vector-eligible source queries per domain, '
            'excluding earlier weight sweep and live pass-rerank query IDs, using SHA256 ordering. Stage all previously audited unembedded '
            'papers with normalized abstract length at least 100, without modifying Pass 1–3 or Supabase. Existing log confirms these '
            'papers had Pass 1 rejection attempts; eligibility here is abstract-only and does not override extraction status. Re-embed using '
            'pinned BGE, legacy whitespace normalization and truncation, record exact text hashes, token counts and model manifest. For each '
            'query compare live cross-domain abstract RPC top100 to the top100 merge of that prefix with local exact cosine scores for all '
            'eligible staged candidates, excluding self and exact source duplicates, deduplicating abstract text. Primary Hit@20 (at least one '
            'historical cross-domain co-citation positive), secondary MRR@100 and Hit@10/50/100 and positive Recall@20/100. Whole-domain '
            'bootstrap/sign flips. Positive-only labels and co-citation proxy; the live BGE baseline may change, and staged contents are '
            'not a real published corpus expansion. All source queries retained. No tuning after scoring.'}


def freeze():
    plan=make_plan();OUT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        if json.loads(PLAN.read_text())!=plan:raise RuntimeError('Frozen study plan changed')
    else:
        with PLAN.open('x') as f:json.dump(plan,f,indent=2)
    return plan


def stage(plan):
    if VECTORS.exists():raise FileExistsError(VECTORS)
    if not STAGED.exists():
        db=store();records=db._fetch('papers','paper_id,title,abstract,domain',plan['staged_ids'])
        if set(records)!=set(plan['staged_ids']):raise RuntimeError('Backlog changed after freeze')
        rows=[]
        for pid in plan['staged_ids']:
            r=records[pid];body=' '.join((r.get('abstract') or '').split())
            if len(body)<100:raise RuntimeError('Frozen eligible abstract changed')
            rows.append({'id':pid,'title':r.get('title'),'field':r.get('domain'),'abstract':r['abstract'],
                         'source_sha256':sha(r['abstract']),'normalized_sha256':sha(body),'extraction_status':'no_accepted_pass_records'})
        with STAGED.open('x') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    rows=[json.loads(line) for line in STAGED.read_text().splitlines()]
    if [r['id'] for r in rows]!=plan['staged_ids'] or any(sha(r['abstract'])!=r['source_sha256'] or sha(' '.join(r['abstract'].split()))!=r['normalized_sha256'] for r in rows):
        raise RuntimeError('Staged source hashes changed')
    meta=json.loads((ROOT/'data/bge_encoder_manifest.json').read_text());encoder=None
    checkpoint=OUT/'checkpoints';checkpoint.mkdir(exist_ok=True);vectors=[];lengths=[]
    for start in range(0,len(rows),64):
        batch=rows[start:start+64];texts=[' '.join(r['abstract'].split()) for r in batch]
        digest=sha(json.dumps([meta['revision'],[r['normalized_sha256'] for r in batch]],sort_keys=True));path=checkpoint/f'{start:05d}-{digest}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:arr=z['vectors'];tokens=z['tokens']
        else:
            if encoder is None:encoder=QueryEncoder(meta);encoder._load()
            tokens=np.asarray([len(encoder.model.tokenizer.encode(t,truncation=False,verbose=False)) for t in texts])
            arr=encoder.model.encode(texts,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
            temp=path.with_suffix('.tmp.npz');np.savez(temp,vectors=arr,tokens=tokens);temp.replace(path)
        if arr.shape!=(len(batch),1024) or not np.isfinite(arr).all() or not np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-4) or tokens.shape!=(len(batch),):raise RuntimeError('Invalid staged embedding checkpoint')
        vectors.append(arr);lengths.append(tokens)
        print(f'Staged {min(start+len(batch),len(rows))}/{len(rows)}',flush=True)
    metadata={'plan_sha256':digest_file(PLAN),'source_sha256':digest_file(STAGED),'encoder':meta,'count':len(rows),
              'truncated_count':int(np.sum(np.concatenate(lengths)>meta['max_seq_length']))}
    temp=VECTORS.with_suffix('.tmp.npz');np.savez_compressed(temp,ids=np.asarray(plan['staged_ids']),vectors=np.vstack(vectors),
                         tokens=np.concatenate(lengths),metadata=json.dumps(metadata,sort_keys=True));temp.replace(VECTORS)
    print(f'Staged {len(rows)} vectors, {metadata["truncated_count"]} exceed token limit',flush=True)


def metrics(ordered,positives):
    ranks=[i for i,pid in enumerate(ordered,1) if pid in positives]
    return {'mrr100':1/min(ranks) if ranks else 0,**{f'hit{k}':int(any(r<=k for r in ranks)) for k in (10,20,50,100)},
            **{f'recall{k}':sum(r<=k for r in ranks)/len(positives) for k in (20,100)}}


def score(plan):
    if RESULT.exists():raise FileExistsError(RESULT)
    staged=[json.loads(line) for line in STAGED.read_text().splitlines()]
    with np.load(VECTORS,allow_pickle=False) as archive:
        ids=archive['ids'].tolist();vectors=archive['vectors'];meta=json.loads(str(archive['metadata'].item()))
    if ids!=plan['staged_ids'] or [r['id'] for r in staged]!=ids or meta['plan_sha256']!=digest_file(PLAN) or meta['source_sha256']!=digest_file(STAGED):
        raise RuntimeError('Staged input mismatch')
    if vectors.shape!=(len(ids),1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):raise RuntimeError('Invalid staged vectors')
    labels={r['id']:set(r['positives']) for r in json.loads((PUZZLE/'raw_cocit_pairs.json').read_text())}
    db=store();checkpoints=OUT/'query_checkpoints';checkpoints.mkdir(exist_ok=True);rows=[]
    for index,item in enumerate(plan['query_items']):
        pid=item['id'];path=checkpoints/f'{index:03d}.json'
        if path.exists():
            record=json.loads(path.read_text());
            if record['query_id']!=pid or record['plan_sha256']!=digest_file(PLAN) or record['vector_sha256']!=digest_file(VECTORS):raise RuntimeError('Query checkpoint differs from plan')
        else:
            source=db.paper(pid);vector=db.stored_vector(pid)
            if source is None or vector is None or source['domain']!=item['domain'] or not source.get('abstract'):raise RuntimeError('Frozen source changed')
            found=db.search_candidates(vector,scope='cross',source_field=item['domain'],exclude=[pid],exclude_abstract=source['abstract'].strip(),limit=100)
            if found.limited:raise RuntimeError('Live RPC cap prevented baseline top100; frozen query retained')
            baseline=[r['paper_id'] for r,_ in found.rows];scores=vectors@vector;combined=[(r['paper_id'],r['abstract'].strip(),score) for r,score in found.rows]
            combined.extend((r['id'],r['abstract'].strip(),float(scores[i])) for i,r in enumerate(staged)
                            if r['field'] and r['field']!=item['domain'] and r['id']!=pid and r['abstract'].strip()!=source['abstract'].strip())
            combined.sort(key=lambda row:(-row[2],row[0]));seen=set();merged=[]
            for candidate,body,_ in combined:
                if body in seen:continue
                seen.add(body);merged.append(candidate)
                if len(merged)==100:break
            record={'query_id':pid,'domain':item['domain'],'plan_sha256':digest_file(PLAN),'vector_sha256':digest_file(VECTORS),
                    'baseline':metrics(baseline,labels[pid]),'expanded':metrics(merged,labels[pid]),'baseline_ids':baseline,'expanded_ids':merged,
                    'staged_in_top20':sum(item in ids for item in merged[:20])}
            with path.open('x') as f:json.dump(record,f,indent=2)
        rows.append(record)
        if (index+1)%15==0:print(f'Scored {index+1}/{len(plan["query_items"])} live queries',flush=True)
    fields=[r['domain'] for r in rows]
    summary={model:{k:float(np.mean([r[model][k] for r in rows])) for k in rows[0][model]} for model in ('baseline','expanded')}
    compare=paired([r['expanded']['hit20'] for r in rows],[r['baseline']['hit20'] for r in rows],fields)
    result={'plan_sha256':digest_file(PLAN),'staged_count':len(ids),'query_count':len(rows),'summary':summary,'primary':compare,
            'mean_staged_in_top20':float(np.mean([r['staged_in_top20'] for r in rows])),'rows':rows}
    with RESULT.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('stage','score'));args=parser.parse_args()
    plan=freeze();stage(plan) if args.command=='stage' else score(plan)
