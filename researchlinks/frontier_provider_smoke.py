"""Real provider check on a public mathematics/CS problem through the combined API."""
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
from deepseek_review import credentials

ROOT=Path(__file__).resolve().parent
CORPUS=ROOT/'data/math/arxiv/frontier_v1'


def run(output):
    if output.exists():raise FileExistsError(output)
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False);token=secrets.token_hex(32)
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):del os.environ[name]
    os.environ.update(RESEARCHLINKS_SUPABASE_URL=env['SUPABASE_URL'],RESEARCHLINKS_SUPABASE_KEY=env['SUPABASE_SERVICE_KEY'],
        RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(token.encode()).hexdigest(),
        RESEARCHLINKS_MATH_INDEX=str(CORPUS/'frontier_complete.index.npz'),RESEARCHLINKS_MATH_PASSAGES=str(CORPUS/'frontier_complete.passages.jsonl'),
        DEEPSEEK_API_KEY=credentials(),RESEARCHLINKS_DEEPSEEK_MODEL='deepseek-v4-pro',RESEARCHLINKS_DEEPSEEK_REASONING_EFFORT='none',
        RESEARCHLINKS_DEEPSEEK_EXPLANATION_MODEL='deepseek-v4-pro',RESEARCHLINKS_EXPLANATION_CACHE=str(ROOT/'data/explanation_cache/deepseek'))
    payload={'problem':'Find mathematical or computer-science techniques for maintaining graph connectivity under time-varying local damage or link failures, drawing from biological and physical networks.',
             'target_discipline':'computer_science','ranking':'llm','top_k':5,'donor_top_k':5}
    record={'protocol':'One public synthetic CS problem, combined live Supabase and full-text index retrieval with explicit DeepSeek model, candidate evidence and fallback verification.'}
    with TestClient(load_app(),headers={'Authorization':f'Bearer {token}'}) as client:
        started=perf_counter();r=client.post('/v1/research/discover',json=payload);r.raise_for_status();body=r.json()
        record['latency_ms']=(perf_counter()-started)*1000
        for name,key in [('scientific_donors','id'),('technical_passages','passage_id')]:
            section=body[name];assert len(section['results'])==5
            assert len({x[key] for x in section['results']})==5
            record[name]={'ranking':section['ranking'],'results':[x[key] for x in section['results']]}
        donor=body['scientific_donors']['results'][0]
        assert donor['field']!='ai_ml' and donor['structured_passes']['status'] in ('available','partial','missing')
        assert hashlib.sha256(donor['abstract'].encode()).hexdigest()==donor['provenance']['source_sha256']
        record['donor_passes']=list(donor['structured_passes']['passes'])
        if all(record[name]['ranking']['applied']=='llm' for name in ('scientific_donors','technical_passages')):
            explain=client.post('/v1/evidence/explain',json={'problem':payload['problem'],'source_kind':'paper','source_id':donor['id']})
            record['explanation']={'status_code':explain.status_code,'response':explain.json()}
            if explain.status_code==200:
                for quote in explain.json()['hypothesis']['citations']:
                    assert donor['abstract'][quote['source_char_start']:quote['source_char_end']]==quote['quote']
        else:
            record['explanation']={'status':'skipped_after_reranker_failure','reason':'provider unavailable or returned invalid output'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();run(a.output)
