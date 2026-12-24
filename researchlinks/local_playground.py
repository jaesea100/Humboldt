"""Loopback-only, no-paid-provider launcher for the live Humboldt research API."""
import hashlib
import os
from pathlib import Path
import secrets

from dotenv import dotenv_values
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from app_v2 import load_app

ROOT = Path(__file__).resolve().parent


def load_playground():
    token = secrets.token_hex(32)
    env = dotenv_values(ROOT.parent / 'Puzzle/.env', interpolate=False)
    corpus = ROOT / 'data/math/technical_focused_v2'
    for name in tuple(os.environ):
        if name.startswith('RESEARCHLINKS_'):
            del os.environ[name]
    os.environ.update(
        RESEARCHLINKS_LOCAL_SOLVER="1",
        RESEARCHLINKS_SUPABASE_URL=env['SUPABASE_URL'],
        RESEARCHLINKS_SUPABASE_KEY=env['SUPABASE_SERVICE_KEY'],
        RESEARCHLINKS_API_KEY_SHA256=hashlib.sha256(token.encode()).hexdigest(),
        RESEARCHLINKS_MATH_INDEX=str(corpus / 'combined.index.npz'),
        RESEARCHLINKS_MATH_PASSAGES=str(corpus / 'combined.passages.jsonl'),
    )
    app = load_app()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1'])
    page = (ROOT / 'local_playground.html').read_text().replace('__LOCAL_TOKEN__', token)

    @app.get('/playground', include_in_schema=False)
    def playground():
        return HTMLResponse(page, headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'})

    print('Temporary local API bearer token:', token, flush=True)
    return app
