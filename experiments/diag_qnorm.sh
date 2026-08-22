#!/usr/bin/env bash
# ==================================================================
# Smoke test for PUZZLE_QNORM (query-side normalization) — FAST, run before
# the full stress A/B. For each query it prints the phrase the classifier
# chose for the P3 leg + the resulting P3-pool families (debug_pool).
#   v1.0 2026-06-08
#
# PASS look: A2/E3 choose a CASCADE-ish phrase and their P3 pool flips to
# cascading_amplification; crack stays cascade (must not regress).
#
# Usage:  bash diag_qnorm.sh
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root (script lives in experiments/)
if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a

PORT=8000; URL="http://localhost:${PORT}"
PING='{"query":"ping","top_k":1}'
free_port(){ lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }

free_port
PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_QNORM=family \
  uvicorn server:app --port ${PORT} > srv_qnorm.log 2>&1 &
until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do sleep 1; done
curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
  | python3 -c "import sys,json;s=json.load(sys.stdin)['scoring'];print('qnorm:',s['qnorm_mode'])"

python3 - <<'PY'
import json, urllib.request
URL="http://localhost:8000/query"
TESTS=[
 ("A2",   "predator removal triggers population explosion in prey species through trophic cascade","cascading_amplification"),
 ("E3",   "progressive accumulation drives system past point of no return","cascading_amplification"),
 ("G2",   "cascade where failure of one node propagates through connected network","network_propagation"),
 ("crack","crack propagates progressively through material under cyclic loading until critical size reached","cascading_amplification"),
]
def probe(q):
    body=json.dumps({"query":q,"top_k":50,"rewrite":False,"debug_pool":True}).encode()
    r=urllib.request.Request(URL,data=body,headers={"content-type":"application/json"})
    with urllib.request.urlopen(r,timeout=120) as resp: return json.load(resp)
for name,q,tgt in TESTS:
    resp=probe(q)
    phrase=resp.get("scoring",{}).get("qnorm_phrase")
    pool=resp.get("pool_debug") or []
    fams={}
    for row in pool: fams[row["family"]]=fams.get(row["family"],0)+1
    top=sorted(fams.items(),key=lambda x:-x[1])[:4]
    n=fams.get(tgt,0)
    print(f"\n{name}  target={tgt}")
    print(f"   chosen P3 phrase: {phrase!r}")
    print(f"   P3 pool: target {n}/{len(pool)} | top: "+", ".join(f"{f.split('_')[0]}:{c}" for f,c in top))
print("\nGOOD if A2/E3 chose a cascade-mechanism phrase and target jumped into the pool;")
print("crack must stay cascade-dominant. Then run the full A/B (PLAN §6).")
PY
free_port
echo "Done."
