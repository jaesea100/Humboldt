"""Local HTTP load validation using real frozen indices and no external model calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent


def cases():
    packets = json.loads((ROOT / 'data/LeanPS/chat_statement_holdout/packets.json').read_text())
    lean = [('/v1/lean/discover', {'proof_state': packet['proof_state'], 'retrieval_method': 'statement_fusion',
                                  'top_k': 20, 'ranking': 'lexical'}) for packet in packets[:32]]
    problems = [
        'Find mathematical techniques for bounding the convergence of randomized iterative algorithms.',
        'Identify methods for proving stability of nonlinear dynamical systems using energy estimates.',
        'Find robust estimators for sparse signals under correlated noise and missing observations.',
        'Identify mathematical tools for estimating spectral gaps in large graph operators.'
    ]
    papers = [('/v1/discover', {'problem': p, 'ranking': 'embedding', 'top_k': 10}) for p in problems]
    math = [('/v1/math/discover', {'problem': p, 'ranking': 'embedding', 'top_k': 10}) for p in problems]
    return {'lean': lean, 'mixed': lean[:8] + papers + math, 'papers':papers}


def signature(body):
    rows = body['results']
    ids = [row.get('id', row.get('passage_id')) for row in rows]
    if not ids or any(item is None for item in ids) or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate results')
    if [row['final_rank'] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Invalid result ranks')
    for row in rows:
        passes=row.get("structured_passes")
        if passes is not None:
            if passes["status"] not in ("available","partial","missing"):raise ValueError("Structured evidence unavailable")
            if hashlib.sha256(row["abstract"].encode()).hexdigest()!=row["provenance"]["source_sha256"]:
                raise ValueError("Source hash mismatch")
            for table,entry in passes["passes"].items():
                digest=hashlib.sha256(json.dumps(entry["extraction"],sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
                if entry["paper_id"]!=row["id"] or entry["source_table"]!=table or entry["record_sha256"]!=digest:
                    raise ValueError("Invalid structured evidence binding")
    return ids


def evaluate(output, *, concurrencies=(1, 4, 8, 16), requests_per_stage=32, selected_workloads=("lean", "mixed"),
             qdrant_url=None, qdrant_collection=None, supabase=False):
    if requests_per_stage < 1 or not concurrencies or any(c < 1 or c > 32 for c in concurrencies):
        raise ValueError("Invalid load configuration")
    if output.exists():
        raise FileExistsError(output)
    key = secrets.token_hex(32)
    env = {name: value for name, value in os.environ.items()
           if not name.startswith('RESEARCHLINKS_') and name not in ('OPENAI_API_KEY', 'QDRANT_API_KEY')}
    env.update(RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(key.encode()).hexdigest(),
               RESEARCHLINKS_LEAN_STATEMENT_CORPUS='data/LeanPS/statements.jsonl',
               RESEARCHLINKS_LEAN_STATEMENT_INDEX='data/LeanPS/statement_lexical',
               RESEARCHLINKS_LEAN_STATEMENT_BM25_INDEX='data/LeanPS/statement_bm25',
               RESEARCHLINKS_MATH_INDEX='data/math/arxiv/pilot_v2.index.npz',
               RESEARCHLINKS_MATH_PASSAGES='data/math/arxiv/pilot_v2.passages.jsonl',
               RESEARCHLINKS_DAILY_REQUEST_QUOTA='10000')
    if bool(qdrant_url) != bool(qdrant_collection):
        raise ValueError("Both Qdrant configuration arguments are required")
    if supabase and qdrant_url:raise ValueError("Choose one live vector backend")
    if qdrant_url:
        env.update(RESEARCHLINKS_QDRANT_URL=qdrant_url,RESEARCHLINKS_QDRANT_COLLECTION=qdrant_collection)
    if supabase:
        from dotenv import dotenv_values
        settings=dotenv_values(ROOT.parent/"Puzzle/.env",interpolate=False)
        env.update(RESEARCHLINKS_SUPABASE_URL=settings["SUPABASE_URL"],RESEARCHLINKS_SUPABASE_KEY=settings["SUPABASE_SERVICE_KEY"])
        if set(selected_workloads)!={"papers"}:raise ValueError("Supabase live load test uses the paper workload")
    if not set(selected_workloads) & {"lean", "mixed"}:
        for name in list(env):
            if name.startswith(("RESEARCHLINKS_LEAN_", "RESEARCHLINKS_MATH_")):
                del env[name]
    with tempfile.TemporaryDirectory(prefix='researchlinks-load-') as temp:
        env['RESEARCHLINKS_QUOTA_DB'] = str(Path(temp) / 'quota.sqlite')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        with (Path(temp) / 'server.log').open('w+') as log:
            server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app_v2:load_app', '--factory',
                                       '--host', '127.0.0.1', '--port', str(port), '--no-access-log'],
                                      cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=120,
                                  headers={'Authorization': f'Bearer {key}'},
                                  limits=httpx.Limits(max_connections=32, max_keepalive_connections=32)) as client:
                    deadline = time.monotonic() + 120
                    while True:
                        try:
                            models = client.get('/v1/models')
                            if models.status_code == 200:
                                break
                        except httpx.ConnectError:
                            pass
                        if server.poll() is not None or time.monotonic() > deadline:
                            log.seek(0)
                            raise RuntimeError(f'Server startup failed: {log.read()[-3000:]}')
                        time.sleep(.5)
                    capabilities = models.json()
                    if set(selected_workloads) & {'lean','mixed'}:
                        assert 'statement_fusion' in capabilities['lean']['retrieval_methods']
                    if qdrant_url:
                        assert capabilities['retrieval']['backend']=='external'
                    if supabase:
                        assert capabilities['retrieval']['backend']=='supabase_pgvector'
                    assert not capabilities['reranking']['configured']
                    assert client.get('/v1/models', headers={'Authorization': 'Bearer invalid'}).status_code == 401
                    workloads = cases()
                    reference = {}
                    for path, payload in [case for name in selected_workloads for case in workloads[name]]:
                        case_id = json.dumps([path, payload], sort_keys=True)
                        if case_id in reference:
                            continue
                        response = client.post(path, json=payload)
                        response.raise_for_status()
                        reference[case_id] = signature(response.json())
                    print('Validated warm-up and sequential references', flush=True)
                    stages = []
                    for name in selected_workloads:
                        workload = workloads[name]
                        for concurrency in concurrencies:
                            tasks = [workload[i % len(workload)] for i in range(requests_per_stage)]
                            def request(case):
                                path, payload = case
                                request_id = uuid.uuid4().hex
                                start = time.perf_counter()
                                try:
                                    response = client.post(path, json=payload, headers={'X-Request-ID':request_id})
                                    if response.status_code != 200:
                                        return {'status':response.status_code,'error':'http_error','ms':(time.perf_counter()-start)*1000,'route':path}
                                    actual = signature(response.json())
                                    expected = reference[json.dumps([path, payload], sort_keys=True)]
                                    error = None if actual == expected and response.headers.get('x-request-id') == request_id else 'response_mismatch'
                                    return {'status':200,'error':error,'ms':(time.perf_counter()-start)*1000,'route':path}
                                except (httpx.HTTPError, ValueError, KeyError) as exc:
                                    return {'status':None,'error':type(exc).__name__,'ms':(time.perf_counter()-start)*1000,'route':path}
                            start = time.perf_counter()
                            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                                rows = list(pool.map(request, tasks))
                            duration = time.perf_counter()-start
                            stats = {'workload':name,'concurrency':concurrency,'requests':len(rows),
                                     'errors':sum(row['error'] is not None for row in rows),
                                     'status_counts':dict(Counter(str(row['status']) for row in rows)),
                                     'throughput_rps':len(rows)/duration,
                                     'latency_ms':{f'p{q}':float(np.percentile([row['ms'] for row in rows],q)) for q in (50,95,99)},
                                     'rows':rows}
                            stages.append(stats)
                            print(json.dumps({k:v for k,v in stats.items() if k!='rows'}), flush=True)
                    result={'protocol':'Real local HTTP, one uvicorn process, authenticated, SQLite quota, warmed reference results. '
                            f'{requests_per_stage} requests per stage; {list(concurrencies)} clients; no external reranking provider. '
                            f'Vector backend: {"live Supabase pgvector" if supabase else ("local Qdrant HTTP" if qdrant_url else "exact NumPy")}. '
                            'Every response compared against sequential result ID ordering and request ID.',
                            'capabilities':capabilities,'stages':stages}
                    output.parent.mkdir(parents=True,exist_ok=True)
                    with output.open('x') as f:
                        json.dump(result,f,indent=2)
                    if any(stage['errors'] for stage in stages):
                        raise RuntimeError('Load validation detected errors; report preserved')
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 4, 8, 16])
    parser.add_argument('--requests-per-stage', type=int, default=32)
    parser.add_argument('--workloads', choices=('lean','mixed','papers'), nargs='+', default=['lean','mixed'])
    parser.add_argument('--qdrant-url')
    parser.add_argument('--qdrant-collection')
    parser.add_argument('--supabase',action='store_true')
    args = parser.parse_args()
    evaluate(args.output, concurrencies=args.concurrency, requests_per_stage=args.requests_per_stage,
             selected_workloads=args.workloads,qdrant_url=args.qdrant_url,qdrant_collection=args.qdrant_collection,supabase=args.supabase)
