"""Append frozen abstract-only donor rows and vectors without overwriting existing records."""
import argparse
import json
from pathlib import Path
import time

import httpx
import numpy as np
from donor_expansion import OUT, PLAN, PAPERS, VECTORS, PUBLICATION, SOURCE_TAG, database, doi_norm, hash_text
from donor_validation import BASE, PLAN as VALIDATION_PLAN
from fresh_index import digest_file
from supabase_coverage_audit import page_ids


def append_only(db,table,records):
    for attempt in range(3):
        try:
            response=db.client.post(table,params={'on_conflict':'paper_id'},json=records,
                headers={'Prefer':'resolution=ignore-duplicates,return=minimal'})
            if response.status_code<300:return
            if response.status_code not in (429,500,502,503,504):raise RuntimeError(f'Supabase {table} append HTTP {response.status_code}')
        except (httpx.TimeoutException,httpx.NetworkError):
            if attempt==2:raise
        if attempt==2:raise RuntimeError(f'Supabase {table} append failed after retries')
        time.sleep(1+attempt)


def publish():
    if PUBLICATION.exists():raise FileExistsError(PUBLICATION)
    baseline=json.loads(BASE.read_text());validation=json.loads(VALIDATION_PLAN.read_text())
    if baseline['plan_sha256']!=digest_file(VALIDATION_PLAN) or len(baseline['rows'])!=validation['count']:raise RuntimeError('Baseline must be frozen and complete first')
    rows=[json.loads(line) for line in PAPERS.read_text().splitlines()]
    with np.load(VECTORS,allow_pickle=False) as archive:ids=archive['ids'].tolist();vectors=archive['vectors'];metadata=json.loads(str(archive['metadata'].item()))
    if (ids!=[row['paper']['paper_id'] for row in rows] or metadata['source_sha256']!=digest_file(PAPERS) or metadata['plan_sha256']!=digest_file(PLAN)
        or vectors.shape!=(len(rows),1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4)):
        raise RuntimeError('Invalid frozen publication vectors')
    by_id={row['paper']['paper_id']:row for row in rows}
    if len(by_id)!=len(rows) or any(row['license']!='CC-BY' or row['license_location'].get('license')!='cc-by' or row['license_location'].get('version')!='publishedVersion'
                  or row['paper']['source']!=SOURCE_TAG or hash_text(row['paper']['abstract'])!=row['source_sha256'] for row in rows):raise RuntimeError('Publication source/license mismatch')
    db=database();current=page_ids(db,'papers','paper_id,doi,source');existing={row['paper_id']:row for row in current};old_ids=set(json.loads((OUT/'preexisting.json').read_text())['paper_ids'])
    if set(ids)&old_ids:raise RuntimeError('Staged papers overlap original corpus')
    doi_map={doi_norm(row['doi']):row['paper_id'] for row in current if row.get('doi') and row['paper_id'] not in by_id}
    if any(doi_norm(row['paper']['doi']) in doi_map for row in rows):raise RuntimeError('A staged DOI now exists under another paper ID')
    for pid in set(ids)&set(existing):
        if existing[pid]['source']!=SOURCE_TAG:raise RuntimeError('Unexpected existing paper ID; no overwrite')
    # Record original membership and verify the non-expansion vector set is unchanged.
    before={row['paper_id'] for row in page_ids(db,'embeddings',filters={'vector_abstract':'not.is.null'})}
    if hash_text('\n'.join(sorted(before-set(ids))))!=validation['old_ids_sha256']:raise RuntimeError('Baseline vector membership changed')
    completed=[];log=OUT/'publication_progress.jsonl'
    for start in range(0,len(rows),32):
        batch=rows[start:start+32];batch_ids=[r['paper']['paper_id'] for r in batch]
        append_only(db,'papers',[r['paper'] for r in batch])
        persisted=db.papers(batch_ids)
        if set(persisted)!=set(batch_ids):raise RuntimeError('Incomplete paper batch')
        for r in batch:
            pid=r['paper']['paper_id'];record=persisted[pid]
            if record['source']!=SOURCE_TAG or hash_text(record['abstract'])!=r['source_sha256'] or record['domain']!=r['paper']['domain']:
                raise RuntimeError('Persisted paper differs from staged data')
        vector_rows=[{'paper_id':pid,'vector_abstract':vectors[start+j].tolist()} for j,pid in enumerate(batch_ids)]
        append_only(db,'embeddings',vector_rows)
        persisted_vectors=db._fetch('embeddings','paper_id,vector_abstract',batch_ids)
        if set(persisted_vectors)!=set(batch_ids):raise RuntimeError('Incomplete vector batch')
        for j,pid in enumerate(batch_ids):
            value=persisted_vectors[pid]['vector_abstract']
            if value is None:
                # A concurrently created canonical-only row is safe to fill only if still null.
                resp=db.client.patch('embeddings',params={'paper_id':'eq.'+pid,'vector_abstract':'is.null'},json={'vector_abstract':vectors[start+j].tolist()})
                if resp.status_code>=300:raise RuntimeError(f'Conditional vector fill HTTP {resp.status_code}')
                value=db.stored_vector(pid)
            remote=db._vector(value)
            if float(remote@vectors[start+j])<.99999:raise RuntimeError('Existing vector differs; no overwrite')
            completed.append(pid)
        with log.open('a') as f:f.write(json.dumps({'start':start,'verified_ids':batch_ids})+'\n');f.flush()
        print(f'Published and verified {len(completed)}/{len(rows)} donors',flush=True)
    after={row['paper_id'] for row in page_ids(db,'embeddings',filters={'vector_abstract':'not.is.null'})}
    if after!=before|set(ids):raise RuntimeError('Final vector membership differs from expected union')
    result={'plan_sha256':digest_file(PLAN),'validation_plan_sha256':digest_file(VALIDATION_PLAN),'source_sha256':digest_file(PAPERS),'vector_sha256':digest_file(VECTORS),
            'new_paper_count':len(ids),'original_papers':len(old_ids),'current_papers':db.count('papers'),
            'original_abstract_vectors':validation['old_vector_count'],'current_abstract_vectors':len(after),
            'paper_ids':completed,'status':'published_verified','protocol':'Append-only Supabase inserts, duplicate conflicts ignored and exact paper hashes and normalized vectors verified. No preexisting records overwritten; no extraction records fabricated.'}
    with PUBLICATION.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='paper_ids'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--publish',action='store_true');a=p.parse_args()
    if not a.publish:raise SystemExit('Use --publish after a complete frozen baseline')
    publish()
