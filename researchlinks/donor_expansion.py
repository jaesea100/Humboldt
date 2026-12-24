"""Independently sample, stage and append licensed cross-science abstract donors to Humboldt."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import time

import httpx
import numpy as np
from dotenv import dotenv_values
from embed_query import QueryEncoder
from fresh_index import digest_file
from supabase_humboldt import SupabaseHumboldt
from supabase_coverage_audit import page_ids

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'data/supabase/donor_expansion_v1'
PLAN=OUT/'plan.json';PAPERS=OUT/'papers.jsonl';VECTORS=OUT/'vectors.npz';PUBLICATION=OUT/'publication.json'
SOURCE_TAG='OpenAlex:Humboldt-donor-v1:CC-BY:publishedVersion'
GROUPS={
 'biology':(11,['biological network dynamics modeling','population adaptation optimization']),
 'chemistry':(16,['reaction network kinetic modeling','chemical systems stochastic simulation']),
 'ecology':(23,['ecosystem network dynamics and stability','diffusion spatial ecological modeling']),
 'neuroscience':(28,['neuronal networks learning dynamics','neural coding stochastic processes']),
 'materials_science':(25,['materials microstructure optimization topology','phase transitions network transport']),
 'geophysics':(19,['geophysical inverse problems numerical modeling','earth systems data assimilation uncertainty']),
 'mechanical_engineering':(22,['distributed control mechanical networks','structural optimization robust dynamics']),
 'epidemiology':(27,['infectious disease network transmission mathematical modeling','epidemic inference stochastic model']),
 'immunology':(24,['immune response dynamical systems modeling','microbial interaction networks competition']),
 'physics':(31,['statistical physics optimization network dynamics','non equilibrium stochastic transport systems']),
}
PER_GROUP=80


def settings():return dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False)

def database():
    env=settings();return SupabaseHumboldt(env['SUPABASE_URL'],env['SUPABASE_SERVICE_KEY'])

def doi_norm(value):return (value or '').lower().removeprefix('https://doi.org/').removeprefix('http://dx.doi.org/').removeprefix('doi:').strip()

def hash_text(value):return hashlib.sha256(value.encode()).hexdigest()

def abstract_from(index):
    if not isinstance(index,dict) or not index:return None
    positions={}
    for word,offsets in index.items():
        if not isinstance(word,str) or not isinstance(offsets,list):return None
        for i in offsets:
            if type(i) is not int or i<0 or i in positions:return None
            positions[i]=word
    if not positions or sorted(positions)!=list(range(len(positions))):return None
    return ' '.join(positions[i] for i in range(len(positions)))


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    plan={'groups':{name:{'field_id':fid,'searches':queries} for name,(fid,queries) in GROUPS.items()},'per_group':PER_GROUP,
          'protocol':'Fixed donor subject and broad methodology search phrases chosen before target benchmark scoring. OpenAlex works 2010–2025, article, not retracted, abstract available, best OA location must explicitly be CC BY and publishedVersion. At most 80 per donor field, alternate search lists, deterministic API returned ranks, exclude already present paper IDs and normalized DOIs, duplicate normalized abstract text within expansion. No benchmark target IDs or query texts consulted. Preserve raw metadata, location license, text hashes and pinned vector fingerprints. Abstract-only additions explicitly lack accepted Pass 1–3 records until processed. No existing rows overwritten.'}
    if PLAN.exists():
        if json.loads(PLAN.read_text())!=plan:raise RuntimeError('Donor selection plan changed')
    else:
        with PLAN.open('x') as f:json.dump(plan,f,indent=2)
    return plan


def read_cached_works(client,api_key,domain,field,query,number):
    directory=OUT/'openalex';directory.mkdir(exist_ok=True);path=directory/f'{domain}-{number}.json'
    if path.exists():return json.loads(path.read_text())
    results=[];cursor='*'
    for page in range(2):
        params={'api_key':api_key,'filter':f'primary_topic.field.id:{field},from_publication_date:2010-01-01,to_publication_date:2025-12-31,has_abstract:true,best_oa_location.license:cc-by,type:article,is_retracted:false',
                'search':query,'per_page':100,'cursor':cursor,'select':'id,doi,title,publication_year,type,is_retracted,abstract_inverted_index,primary_topic,best_oa_location,open_access,authorships,primary_location,cited_by_count'}
        r=client.get('https://api.openalex.org/works',params=params)
        if r.status_code!=200:raise RuntimeError(f'OpenAlex HTTP {r.status_code} for {domain}')
        payload=r.json();results.extend(payload['results']);cursor=payload['meta'].get('next_cursor')
        if not cursor or not payload['results']:break
        time.sleep(.15)
    with path.open('x') as f:json.dump(results,f,ensure_ascii=False)
    return results


def acquire(plan):
    if PAPERS.exists():raise FileExistsError(PAPERS)
    db=database();existing=page_ids(db,'papers','paper_id,doi');ids={r['paper_id'] for r in existing};dois={doi_norm(r.get('doi')) for r in existing if r.get('doi')}
    existing_manifest={'paper_ids':sorted(ids),'doi_sha256':hash_text('\n'.join(sorted(dois)))}
    if not (OUT/'preexisting.json').exists():
        with (OUT/'preexisting.json').open('x') as f:json.dump(existing_manifest,f)
    api_key=settings().get('OPENALEX_API_KEY')
    if not api_key:raise RuntimeError('OpenAlex credential unavailable')
    accepted=[];seen_text=set();rejections=Counter()
    with httpx.Client(timeout=45,follow_redirects=False) as client:
        for domain,group in plan['groups'].items():
            lists=[read_cached_works(client,api_key,domain,group['field_id'],query,i) for i,query in enumerate(group['searches'])]
            count=0
            for ordinal in range(max(map(len,lists))):
                if count>=plan['per_group']:break
                for number,works in enumerate(lists):
                    if ordinal>=len(works) or count>=plan['per_group']:continue
                    work=works[ordinal];pid=work['id'].rsplit('/',1)[-1];doi=doi_norm(work.get('doi'));location=work.get('best_oa_location') or {};topic=work.get('primary_topic') or {};field=(topic.get('field') or {}).get('id','').rsplit('/',1)[-1]
                    if pid in ids or (doi and doi in dois):rejections['already_present_or_duplicate']+=1;continue
                    if location.get('license')!='cc-by' or location.get('version')!='publishedVersion' or field!=str(group['field_id']) or work.get('is_retracted') or not doi:
                        rejections['metadata_or_license']+=1;continue
                    abstract=abstract_from(work.get('abstract_inverted_index'));title=work.get('title')
                    if not title or not abstract or len(abstract)<100 or len(abstract)>15000:rejections['invalid_abstract']+=1;continue
                    digest=hash_text(abstract)
                    if digest in seen_text:rejections['duplicate_abstract']+=1;continue
                    oa=work.get('open_access') or {};venue=(work.get('primary_location') or {}).get('source') or {}
                    row={'paper_id':pid,'title':title,'abstract':abstract,'domain':domain,'doi':work['doi'],'year':work.get('publication_year'),
                         'source':SOURCE_TAG,'journal':venue.get('display_name'),'publisher':venue.get('host_organization_name'),'venue_type':venue.get('type'),
                         'is_oa':True,'oa_status':oa.get('oa_status'),'oa_url':location.get('landing_page_url') or location.get('pdf_url') or oa.get('oa_url'),
                         'authors':[a['author']['display_name'] for a in work.get('authorships',[]) if (a.get('author') or {}).get('display_name')]}
                    accepted.append({'paper':row,'license':'CC-BY','license_basis':'OpenAlex best_oa_location publishedVersion',
                                     'license_location':location,'openalex_id':work['id'],'source_sha256':digest,
                                     'selection':{'field':field,'search_index':number,'rank':ordinal+1}})
                    ids.add(pid);dois.add(doi);seen_text.add(digest);count+=1
            print(domain,count,'accepted',flush=True)
    if not accepted:raise RuntimeError('No eligible records')
    with PAPERS.open('x') as f:
        for row in accepted:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (OUT/'acquisition.json').open('x') as f:json.dump({'plan_sha256':digest_file(PLAN),'count':len(accepted),'fields':Counter(r['paper']['domain'] for r in accepted),'rejections':rejections,'source_sha256':digest_file(PAPERS)},f,indent=2)


def stage():
    if VECTORS.exists():raise FileExistsError(VECTORS)
    rows=[json.loads(line) for line in PAPERS.read_text().splitlines()];meta=json.loads((ROOT/'data/bge_encoder_manifest.json').read_text());checkpoint=OUT/'checkpoints';checkpoint.mkdir(exist_ok=True)
    arrays=[];tokens=[];encoder=None
    for start in range(0,len(rows),64):
        batch=rows[start:start+64];texts=[' '.join(r['paper']['abstract'].split()) for r in batch]
        if any(hash_text(r['paper']['abstract'])!=r['source_sha256'] for r in batch):raise RuntimeError('Source text fingerprint mismatch')
        identity=hash_text(json.dumps([meta['revision'],[r['source_sha256'] for r in batch]]));path=checkpoint/f'{start:05d}-{identity}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:vector=data['vectors'];length=data['tokens']
        else:
            if encoder is None:encoder=QueryEncoder(meta);encoder._load()
            length=np.array([len(encoder.model.tokenizer.encode(t,truncation=False,verbose=False)) for t in texts]);vector=encoder.model.encode(texts,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
            tmp=path.with_suffix('.tmp.npz');np.savez(tmp,vectors=vector,tokens=length);tmp.replace(path)
        if vector.shape!=(len(batch),1024) or not np.isfinite(vector).all() or not np.allclose(np.linalg.norm(vector,axis=1),1,atol=1e-4):raise RuntimeError('Invalid embedding checkpoint')
        arrays.append(vector);tokens.append(length);print(f'Embedded {min(start+len(batch),len(rows))}/{len(rows)}',flush=True)
    tmp=VECTORS.with_suffix('.tmp.npz');np.savez_compressed(tmp,ids=np.asarray([r['paper']['paper_id'] for r in rows]),vectors=np.vstack(arrays),tokens=np.concatenate(tokens),metadata=json.dumps({'source_sha256':digest_file(PAPERS),'plan_sha256':digest_file(PLAN),'encoder':meta}));tmp.replace(VECTORS)
    print('Staging completed',len(rows),'truncated:',int(np.sum(np.concatenate(tokens)>meta['max_seq_length'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('acquire','stage'));a=p.parse_args();plan=freeze();acquire(plan) if a.command=='acquire' else stage()
