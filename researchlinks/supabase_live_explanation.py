"""Test one evidence-backed hypothesis from a live public Humboldt paper."""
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


def evaluate(output):
    if output.exists():raise FileExistsError(output)
    original=json.loads((ROOT/'data/operations/supabase_live_v1.json').read_text())
    pid=original['observations'][2]['ids'][0]
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False)
    key=secrets.token_hex(32)
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):del os.environ[name]
    os.environ.update(RESEARCHLINKS_SUPABASE_URL=env['SUPABASE_URL'],RESEARCHLINKS_SUPABASE_KEY=env['SUPABASE_SERVICE_KEY'],
        RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(key.encode()).hexdigest(),DEEPSEEK_API_KEY=credentials(),
        RESEARCHLINKS_DEEPSEEK_EXPLANATION_MODEL='deepseek-v4-pro',
        RESEARCHLINKS_EXPLANATION_CACHE=str(ROOT/'data/explanation_cache/deepseek'))
    payload={'problem':'Find scientific techniques for inferring causal feedback mechanisms in systems with sparse noisy observations.',
             'source_kind':'paper','source_id':pid}
    observations=[]
    with TestClient(load_app(),headers={'Authorization':f'Bearer {key}'}) as client:
        doc=client.get('/v1/documents/'+pid);doc.raise_for_status();source=doc.json()['document']
        for _ in range(2):
            start=perf_counter();response=client.post('/v1/evidence/explain',json=payload);elapsed=(perf_counter()-start)*1000
            observations.append({'status_code':response.status_code,'latency_ms':elapsed,'response':response.json()})
            if response.status_code!=200:break
            body=response.json();assert body['scientific_status']=='unverified_hypothesis'
            assert body['generation']['derived_context_included']
            for quote in body['hypothesis']['citations']:
                assert source['abstract'][quote['source_char_start']:quote['source_char_end']]==quote['quote']
            for table,digest in body['source_provenance']['derived_context']['record_hashes'].items():
                assert source['structured_passes']['passes'][table]['record_sha256']==digest
    report={'protocol':'Real public synthetic problem and live Supabase source selected by the previously tested discovery API. DeepSeek Pro '
            'gets source abstract and bounded Pass 1–3 context, validates exact quotes against the original abstract, and repeats for cache replay. '
            'No relevance claim or database changes.','paper_id':pid,'observations':observations}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({'statuses':[r['status_code'] for r in observations],'latency_ms':[r['latency_ms'] for r in observations],
                      'generations':[r['response'].get('generation') for r in observations]},indent=2))
    if len(observations)!=2 or not all(r['status_code']==200 for r in observations) or not observations[-1]['response']['generation']['cache_hit']:
        raise RuntimeError('Live explanation not verified; saved diagnostic')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args();evaluate(args.output)
