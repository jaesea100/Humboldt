#!/usr/bin/env bash
# ==================================================================
# Recall diagnostic for the A2/E3/G2 failures.
#   v1.0 2026-06-08
#
# Question it answers: are the target-family papers even in the fused
# candidate pool (pre domain-cap, pre-rerank)? If NO -> recall failure,
# no reranker can help, escalate to Stage 2. If YES -> they're in the pool
# but mis-ranked, so a mechanism-aware reranker could still work.
#
# Uses the new debug_pool flag (server.py 2026-06-08). Rerank OFF, top_k=50.
#
# Usage:  bash diag_recall.sh      (run from puzzle/ with your normal venv)
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root (script lives in experiments/)
if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
# Source only valid KEY=VALUE lines so a stray line in .env can't error.
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a

PORT=8000; URL="http://localhost:${PORT}"
PING='{"query":"ping","top_k":1}'
free_port(){ lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }

free_port
PUZZLE_FUSION=baseline PUZZLE_RERANK=off uvicorn server:app --port ${PORT} > srv_diag.log 2>&1 &
until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do sleep 1; done
curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
  | python3 -c "import sys,json;print('ACTIVE:',json.load(sys.stdin)['scoring'])"

python3 - <<'PY'
import json, urllib.request

URL = "http://localhost:8000/query"
# (query, target_family) — exact strings + a rewrite toggle per the stress suite.
# A-category queries run rewrite=False; E/G in the suite vary, so we probe BOTH
# rewrite settings for the failing ones to see the pool the test actually used.
TESTS = [
    ("crack propagates progressively through material under cyclic loading until critical size reached", "cascading_amplification"),
    ("predator removal triggers population explosion in prey species through trophic cascade", "cascading_amplification"),
    ("progressive accumulation drives system past point of no return", "cascading_amplification"),
    ("cascade where failure of one node propagates through connected network", "network_propagation"),
]

def probe(query, rewrite):
    body = json.dumps({"query": query, "top_k": 50, "rewrite": rewrite, "debug_pool": True}).encode()
    req = urllib.request.Request(URL, data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)

def summarize(pool, target):
    fams = {}
    first_rank = None
    for row in pool:
        f = row["family"]
        fams[f] = fams.get(f, 0) + 1
        if f == target and first_rank is None:
            first_rank = row["rank"]
    return fams, first_rank

for query, target in TESTS:
    print("\n" + "="*72)
    print(f"QUERY: {query}")
    print(f"TARGET: {target}")
    for rw in (False, True):
        try:
            resp = probe(query, rw)
        except Exception as e:
            print(f"  rewrite={rw}: ERROR {e}"); continue
        pool = resp.get("pool_debug") or []
        fams, fr = summarize(pool, target)
        n_target = fams.get(target, 0)
        srch = resp.get("query_searched", query)
        top = sorted(fams.items(), key=lambda x: -x[1])[:6]
        verdict = (f"target IN pool: {n_target}/{len(pool)}, first at rank {fr}"
                   if n_target else f"target ABSENT from pool of {len(pool)}  <-- RECALL FAILURE")
        print(f"  rewrite={rw} (searched: {srch!r})")
        print(f"    {verdict}")
        print(f"    pool families: " + ", ".join(f"{f}:{n}" for f, n in top))

print("\nREAD-OUT:")
print("  target ABSENT for a query  -> recall failure; reranking can never fix it -> Stage 2.")
print("  target PRESENT but low rank -> in pool, mis-ranked; a mechanism-aware reranker could help.")
PY

free_port
echo "Done. (server log: srv_diag.log)"
