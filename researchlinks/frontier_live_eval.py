"""Frozen mathematics/CS-focused evaluation against live Supabase and licensed technical passages."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
from time import perf_counter

from dotenv import dotenv_values
from fastapi.testclient import TestClient
from app_v2 import load_app
from fresh_index import digest_file
from supabase_humboldt import SupabaseHumboldt
from supabase_coverage_audit import page_ids

ROOT=Path(__file__).resolve().parent
CORPUS=ROOT/'data/math/arxiv/frontier_v1'
OUT=ROOT/'data/supabase/frontier_validation_v1'
PLAN=OUT/'plan.json';PACKETS=OUT/'packets.json';KEY=OUT/'key.json';RESULT=OUT/'results.json'
SOURCE=ROOT/'data/CPR/official/eval'
# Known-target development questions authored from acquisition titles and technical topics.
DEV=[
 ('computer_science','2107.05928','How can a graph reasoning system express connectivity after deleting a bounded set of vertices, as needed to reason about failure resilience in biological networks?'),
 ('computer_science','2512.00314','How can one count and approximately uniformly sample equivalence classes of concurrent executions recognized by a finite automaton, to model independent reaction sequences?'),
 ('mathematics','2412.17115','How can spectral multiplicities of bounded-degree Cayley graphs inform sparsest-cut analysis for network diffusion and transport?'),
 ('computer_science','2510.01069','How can type-theoretic proof checking use propositions as types to verify intermediate steps of a language model reasoning trace?'),
 ('computer_science','2510.00802','How can an evolutionary search algorithm use reinforcement learning to choose mutations when optimizing molecular structures under expensive evaluations?'),
 ('computer_science','2510.00758','How can a distributed algorithm maintain graph cores under local updates without central coordination, motivated by changing ecological interaction networks?'),
 ('mathematics','2510.00823','How can a geometry-aware proximal optimization method generalize Euclidean updates to non-Euclidean spaces for constrained physical energy landscapes?'),
 ('computer_science','2410.01779','How can algebraic structure let independently solved subproblems compose into a global reasoning solution in a neural network?'),
 ('mathematics','2510.01021','How can sharp finite-dimensional non-asymptotic inequalities control random matrix models of noisy biological covariance measurements?'),
 ('mathematics','2508.00165','How can invariant and inertial manifolds reduce non-autonomous dynamical systems with time-varying ecological forcing?'),
 ('mathematics','2506.21315','What techniques relate linear and multilinear Kakeya estimates in three-dimensional directional transport geometry?'),
 ('mathematics','2506.02947','What algebraic conditions ensure nonvanishing Fourier minors over real or finite fields for sparse measurements?')]


def normalize_doi(value):
    return (value or '').lower().removeprefix('https://doi.org/').removeprefix('http://dx.doi.org/').removeprefix('doi:').strip()


def freeze():
    if any(p.exists() for p in (PLAN,PACKETS,KEY)):raise FileExistsError('Frontier plan already frozen')
    OUT.mkdir(parents=True,exist_ok=True)
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False);db=SupabaseHumboldt(env['SUPABASE_URL'],env['SUPABASE_SERVICE_KEY'])
    live=page_ids(db,'papers','paper_id,doi,domain');embedded={row['paper_id'] for row in page_ids(db,'embeddings',filters={'vector_abstract':'not.is.null'})}
    by_doi={}
    for row in live:
        doi=normalize_doi(row.get('doi'))
        if doi:by_doi.setdefault(doi,[]).append(row)
    queries=[r for r in map(json.loads,(SOURCE/'eval.jsonl').open()) if r['field'] in ('Mathematics','Computer Science')]
    query_targets={r['positive']['corpusid'] for r in queries}
    docs={r['corpusid']:r for r in map(json.loads,(SOURCE/'papers.jsonl').open()) if r['corpusid'] in query_targets}
    if len(queries)!=100:raise RuntimeError('Expected all 100 official target-discipline questions')
    packets=[];answers=[]
    for item in sorted(queries,key=lambda r:r['query_id']):
        target=item['positive']['corpusid'];doi=normalize_doi((docs[target].get('externalIds') or {}).get('DOI'))
        matches=[r for r in by_doi.get(doi,[]) if r['paper_id'] in embedded]
        discipline='mathematics' if item['field']=='Mathematics' else 'computer_science'
        eligible=[r['paper_id'] for r in matches if discipline=='mathematics' or (r.get('domain') and r['domain']!='ai_ml')]
        packets.append({'query_id':item['query_id'],'target_discipline':discipline,'problem':item['query'],'sample':'official_cpr'})
        answers.append({'query_id':item['query_id'],'target_ids':eligible,'embedded_doi_matches':[r['paper_id'] for r in matches]})
    for i,(discipline,identifier,problem) in enumerate(DEV):
        query_id=f'development-{i+1:02d}';packets.append({'query_id':query_id,'target_discipline':discipline,'problem':problem,'sample':'technical_development'})
        answers.append({'query_id':query_id,'technical_target':'arxiv:'+identifier})
    plan={'inputs':{p.name:digest_file(p) for p in (SOURCE/'eval.jsonl',SOURCE/'papers.jsonl',CORPUS/'frontier.units.jsonl')},
          'live_counts_at_freeze':{'papers':len(live),'abstract_embeddings':len(embedded)},'query_count':len(packets),
          'protocol':'All 100 official Mathematics and Computer Science CPR questions, no outcome selection. Determine live donor target coverage by exact normalized DOI and embedded vector presence, using the target discipline filter (CS excludes AI/ML; math has no matching live donor field). '
          'Additionally, 12 development-only cross-disciplinary research prompts with known technical source documents selected from licensed corpus titles before index scoring. Query the actual integrated /v1/research/discover endpoint with embedding ranking, 20 donor results and 10 technical passages. Verify result rank and unique IDs, cross-field filter, exact source text and pass-record hashes, technical offsets and attribution. No provider calls; historical CPR labels remain separate from requests. Report all HTTP failures, official target coverage and descriptive Hit@20 over all and eligible official queries, development document Hit@10. No scientific success claim from functional checks or source-derived questions.'}
    with PLAN.open('x') as f:json.dump(plan,f,indent=2)
    with PACKETS.open('x') as f:json.dump(packets,f,indent=2)
    with KEY.open('x') as f:json.dump({'plan_sha256':digest_file(PLAN),'packet_sha256':digest_file(PACKETS),'answers':answers},f,indent=2)
    print('Frozen',len(packets),'queries,',sum(bool(r.get('target_ids')) for r in answers),'eligible exact DOI targets',flush=True)


def run():
    if RESULT.exists():raise FileExistsError(RESULT)
    plan=json.loads(PLAN.read_text());packets=json.loads(PACKETS.read_text());key=json.loads(KEY.read_text())
    if key['plan_sha256']!=digest_file(PLAN) or key['packet_sha256']!=digest_file(PACKETS):raise RuntimeError('Frozen input mismatch')
    for source_path in (SOURCE/'eval.jsonl',SOURCE/'papers.jsonl',CORPUS/'frontier.units.jsonl'):
        if digest_file(source_path)!=plan['inputs'][source_path.name]:raise RuntimeError('Frozen source changed')
    with __import__('numpy').load(CORPUS/'frontier.index.npz',allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata'].item()))
    if metadata['source_sha256']!=plan['inputs']['frontier.units.jsonl']:raise RuntimeError('Technical index differs from frozen source')
    run_identity={'plan_sha256':digest_file(PLAN),'index_sha256':digest_file(CORPUS/'frontier.index.npz'),'passages_sha256':digest_file(CORPUS/'frontier.passages.jsonl')}
    run_path=OUT/'run_identity.json'
    if run_path.exists() and json.loads(run_path.read_text())!=run_identity:raise RuntimeError('Validation run identity changed')
    if not run_path.exists():run_path.write_text(json.dumps(run_identity,indent=2))
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False);secret=secrets.token_hex(32)
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):del os.environ[name]
    os.environ.update(RESEARCHLINKS_SUPABASE_URL=env['SUPABASE_URL'],RESEARCHLINKS_SUPABASE_KEY=env['SUPABASE_SERVICE_KEY'],
        RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(secret.encode()).hexdigest(),
        RESEARCHLINKS_MATH_INDEX=str(CORPUS/'frontier.index.npz'),RESEARCHLINKS_MATH_PASSAGES=str(CORPUS/'frontier.passages.jsonl'))
    source={}
    for path in list(CORPUS.glob('*.input.jsonl'))+list(CORPUS.parent.glob('*.input.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line);source[row['document_id']]=row['source']
    checkpoint=OUT/'checkpoints';checkpoint.mkdir(exist_ok=True)
    with TestClient(load_app(),headers={'Authorization':f'Bearer {secret}'}) as client:
        models=client.get('/v1/models');models.raise_for_status();capabilities=models.json()
        assert capabilities['retrieval']['backend']=='supabase_pgvector' and capabilities['mathematics']['frontier_discovery']
        def request(task):
            i,packet=task;file=checkpoint/f'{i:03d}.json'
            if file.exists():
                saved=json.loads(file.read_text())
                if saved['query_id']!=packet['query_id'] or saved.get('run_identity')!=run_identity:raise RuntimeError('Saved query checkpoint differs')
                return saved
            started=perf_counter();record={'query_id':packet['query_id'],'sample':packet['sample'],'target_discipline':packet['target_discipline'],'run_identity':run_identity}
            try:
                response=client.post('/v1/research/discover',json={'problem':packet['problem'],'target_discipline':packet['target_discipline'],
                                    'ranking':'embedding','top_k':10,'donor_top_k':20})
                record['status_code']=response.status_code;response.raise_for_status();body=response.json()
                donors=body['scientific_donors'];technical=body['technical_passages'];papers=donors['results'];passages=technical['results']
                if len(papers)!=20 or len(passages)!=10:raise ValueError('Underfilled result')
                for items,id_key in ((papers,'id'),(passages,'passage_id')):
                    if len({row[id_key] for row in items})!=len(items) or [r['final_rank'] for r in items]!=list(range(1,len(items)+1)):
                        raise ValueError('Invalid result order')
                if packet['target_discipline']=='computer_science' and any(not r.get('field') or r['field']=='ai_ml' for r in papers):
                    raise ValueError('Invalid cross-domain donor')
                for row in papers:
                    if hashlib.sha256(row['abstract'].encode()).hexdigest()!=row['provenance']['source_sha256']:
                        raise ValueError('Invalid paper source hash')
                    structured=row['structured_passes']
                    if structured['status']=='unavailable':raise ValueError('Pass retrieval unavailable')
                    for table,entry in structured['passes'].items():
                        encoded=json.dumps(entry['extraction'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
                        if entry['paper_id']!=row['id'] or entry['source_table']!=table or hashlib.sha256(encoded).hexdigest()!=entry['record_sha256']:
                            raise ValueError('Invalid pass provenance')
                    for citation in structured.get('source_grounding',{}).get('citations',[]):
                        if row['abstract'][citation['char_start']:citation['char_end']]!=citation['quote']:raise ValueError('Invalid paper grounding')
                for passage in passages:
                    text=source[passage['document_id']]
                    if hashlib.sha256(text.encode()).hexdigest()!=passage['source_sha256'] or text[passage['source_char_start']:passage['source_char_end']]!=passage['text']:
                        raise ValueError('Invalid technical source offsets')
                    if not passage.get('license') or not passage.get('document_authors') or not passage['document_field'].startswith(('math.','cs.')):raise ValueError('Invalid technical attribution')
                record.update(donor_ids=[r['id'] for r in papers],donor_fields=[r['field'] for r in papers],
                              technical_ids=[r['document_id'] for r in passages],technical_kinds=[r['kind'] for r in passages],
                              pass_coverage={table:sum(table in r['structured_passes']['passes'] for r in papers) for table in ('pass_1','pass_2','pass_3')},
                              exact_grounding=sum(bool(r['structured_passes'].get('source_grounding',{}).get('citations')) for r in papers))
            except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)[:160]
            record['latency_ms']=(perf_counter()-started)*1000
            with file.open('x') as f:json.dump(record,f,indent=2)
            return record
        rows=[]
        # Keep pressure on the remote database modest, while exercising concurrent requests.
        for start in range(0,len(packets),4):
            with ThreadPoolExecutor(max_workers=4) as pool:rows.extend(pool.map(request,enumerate(packets[start:start+4],start)))
            if (start+4)%20==0 or start+4>=len(packets):print(f'Validated {len(rows)}/{len(packets)} requests',flush=True)
    official=[];dev=[]
    for row,answer in zip(rows,key['answers']):
        if row['query_id']!=answer['query_id']:raise RuntimeError('Answer key order mismatch')
        if row['sample']=='official_cpr':
            targets=set(answer['target_ids']);official.append({'query_id':row['query_id'],'discipline':row['target_discipline'],
                'eligible':bool(targets),'hit20':bool(targets&set(row.get('donor_ids',[])))})
        else:dev.append({'query_id':row['query_id'],'discipline':row['target_discipline'],'hit10':answer['technical_target'] in row.get('technical_ids',[])})
    import numpy as np
    success=[r for r in rows if 'error' not in r]
    report={'plan_sha256':digest_file(PLAN),'index_sha256':digest_file(CORPUS/'frontier.index.npz'),'capabilities':capabilities,
            'requests':len(rows),'successful':len(success),'failures':len(rows)-len(success),
            'official_queries':len(official),'official_eligible_targets':sum(r['eligible'] for r in official),'official_hit20':sum(r['hit20'] for r in official),
            'development_queries':len(dev),'development_hit10':sum(r['hit10'] for r in dev),
            'latency_ms':{f'p{q}':float(np.percentile([r['latency_ms'] for r in rows],q)) for q in (50,95,99)},
            'donor_field_counts':dict(Counter(field for r in success for field in r['donor_fields'])),
            'pass_coverage':{table:sum(r['pass_coverage'][table] for r in success) for table in ('pass_1','pass_2','pass_3')},
            'exact_grounded_donors':sum(r['exact_grounding'] for r in success),'official':official,'development':dev,'rows':rows}
    with RESULT.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','official','development','capabilities')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('freeze','run'));a=p.parse_args();freeze() if a.command=='freeze' else run()
