"""Read-only live Humboldt API integration probe; never writes Supabase tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
from time import perf_counter

from dotenv import dotenv_values
from fastapi.testclient import TestClient
from app_v2 import load_app


def evaluate(output, with_provider=False):
    if output.exists():raise FileExistsError(output)
    settings=dotenv_values(Path(__file__).resolve().parent.parent/'Puzzle/.env',interpolate=False)
    url=settings.get('SUPABASE_URL');key=settings.get('SUPABASE_SERVICE_KEY')
    if not url or not key:raise RuntimeError('Existing Puzzle Supabase server credentials unavailable')
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):del os.environ[name]
    token=secrets.token_hex(32)
    os.environ.update(RESEARCHLINKS_SUPABASE_URL=url,RESEARCHLINKS_SUPABASE_KEY=key,
                      RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(token.encode()).hexdigest())
    if with_provider:
        from deepseek_review import credentials
        os.environ.update(DEEPSEEK_API_KEY=credentials(),RESEARCHLINKS_DEEPSEEK_MODEL='deepseek-v4-pro',
                          RESEARCHLINKS_DEEPSEEK_REASONING_EFFORT='none')
    started=perf_counter();app=load_app();startup_ms=(perf_counter()-started)*1000
    problem='Find scientific techniques for inferring causal feedback mechanisms in systems with sparse noisy observations.'
    with TestClient(app,headers={'Authorization':f'Bearer {token}'}) as client:
        models=client.get('/v1/models');models.raise_for_status();capabilities=models.json()
        assert capabilities['retrieval']['backend']=='supabase_pgvector'
        status=client.get('/api/status');status.raise_for_status()
        fields=client.get('/api/fields');fields.raise_for_status();domains=fields.json()
        assert domains
        observations=[]
        for scope in ('all','cross'):
            payload={'problem':problem,'scope':scope,'top_k':10,'ranking':'embedding'}
            if scope=='cross':payload['source_field']=domains[0]
            started=perf_counter();response=client.post('/v1/discover',json=payload);elapsed=(perf_counter()-started)*1000
            response.raise_for_status();body=response.json();rows=body['results']
            assert len(rows)==10 and len({r['id'] for r in rows})==10
            assert [r['final_rank'] for r in rows]==list(range(1,11))
            if scope=='cross':assert all(r['field'] and r['field']!=domains[0] for r in rows)
            for row in rows:
                assert hashlib.sha256(row['abstract'].encode()).hexdigest()==row['provenance']['source_sha256']
                assert row['structured_passes']['status'] in ('available','partial','missing')
                for table,entry in row['structured_passes']['passes'].items():
                    assert entry['paper_id']==row['id'] and entry['source_table']==table
                    digest=hashlib.sha256(json.dumps(entry['extraction'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
                    assert entry['record_sha256']==digest
            observations.append({'scope':scope,'latency_ms':elapsed,'retrieval':body['retrieval'],'ranking':body['ranking'],
                                 'ids':[r['id'] for r in rows],'field_counts':{field:sum(r['field']==field for r in rows) for field in sorted({r['field'] for r in rows if r['field']})},
                                 'pass_coverage':{table:sum(table in r['structured_passes']['passes'] for r in rows) for table in ('pass_1','pass_2','pass_3')}})
            print(json.dumps(observations[-1]),flush=True)
        first=observations[0]['ids'][0]
        doc=client.get('/v1/documents/'+first);doc.raise_for_status();document=doc.json()
        assert document['document']['id']==first and document['document']['structured_passes']['status'] in ('available','partial','missing')
        connection=client.get('/api/connections/'+first,params={'scope':'cross'});connection.raise_for_status()
        related=connection.json();assert all(row['id']!=first and row['field']!=document['document']['field'] for row in related['results'])
        if with_provider:
            payload={'problem':problem,'scope':'all','top_k':10,'ranking':'llm'}
            for attempt in range(2):
                started=perf_counter();response=client.post('/v1/discover',json=payload);elapsed=(perf_counter()-started)*1000
                response.raise_for_status();body=response.json();rows=body['results']
                assert len(rows)==10 and all(row['structured_passes']['status'] in ('available','partial','missing') for row in rows)
                observations.append({'scope':'all','latency_ms':elapsed,'retrieval':body['retrieval'],'ranking':body['ranking'],
                                     'ids':[r['id'] for r in rows]})
                print(json.dumps(observations[-1]),flush=True)
        report={'protocol':'Read-only live Supabase API. Two public problem searches (all and cross-field), exact source hashing, '
                'stored Pass 1–3 provenance, direct document lookup and source-paper related search. Optional real provider and repeat cache check. '
                'No database mutations, scientific relevance judgments, or corpus-wide performance inference.',
                'startup_ms':startup_ms,'capabilities':capabilities,'fields':domains,'observations':observations,
                'document_pass_coverage':list(document['document']['structured_passes']['passes']),
                'source_connections':len(related['results'])}
        with output.open('x') as f:json.dump(report,f,indent=2)
        if with_provider and not (all(r['ranking']['applied']=='llm' for r in observations[-2:]) and observations[-1]['ranking']['cache_hit'] and observations[-1]['ids']==observations[-2]['ids']):
            raise RuntimeError('Live reranker did not pass; report retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--with-provider',action='store_true');args=parser.parse_args()
    evaluate(args.output,args.with_provider)
