#!/usr/bin/env bash
# ==================================================================
# Sweep PUZZLE_QNORM_BLEND to find the value that keeps the 26/28 stress win
# while restoring cross-domain breadth (the Q5 narrowing under full replace).
#   v1.0 2026-06-08
#
# For each beta it runs BOTH: the stress suite (core pass + mech) and a demo
# breadth probe (distinct domains for Q1/Q2/Q5). Pick the largest beta that
# keeps stress at 26/28 AND lifts Q5 domains back up.
#
# Reference points (already known):
#   qnorm OFF      : stress 23/28 mech 0.807 | Q1=3dom Q2=3dom Q5=6dom
#   beta=1.0(full) : stress 26/28 mech 0.907 | Q1=5dom Q2=4dom Q5=4dom
#
# Usage:  bash run_qnorm_blend_sweep.sh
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
wait_up(){ until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do sleep 1; done; }

arm(){  # $1=beta $2=outtag
  local beta="$1"; local tag="$2"
  echo ""; echo "########## BLEND beta=${beta} ##########"
  free_port
  PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_QNORM=family PUZZLE_QNORM_BLEND=${beta} \
    uvicorn server:app --port ${PORT} > "srv_blend_${tag}.log" 2>&1 &
  wait_up
  # stress
  python eval/stress_test.py --server "${URL}" --categories ABCDEFGH --output "blend_${tag}" --quiet
  # demo breadth
  python3 - "$beta" <<'PY'
import json, urllib.request, sys
beta=sys.argv[1]; URL="http://localhost:8000/query"
Q=[("Q1","When does gradual stress accumulation cause a sudden, irreversible failure?"),
   ("Q2","How do small local changes amplify into system-wide consequences?"),
   ("Q5","What makes a process spread through a medium driven by a gradient or difference?")]
def probe(q):
    b=json.dumps({"query":q,"top_k":8,"rewrite":False}).encode()
    r=urllib.request.Request(URL,data=b,headers={"content-type":"application/json"})
    with urllib.request.urlopen(r,timeout=120) as resp: return json.load(resp)
out=[]
for n,q in Q:
    res=probe(q).get("results") or []
    doms=len({r.get("domain") for r in res})
    fam=max(({r.get("mechanism_family","?") for r in res}), key=lambda f:sum(1 for r in res if r.get("mechanism_family")==f))
    out.append(f"{n}={doms}dom/{fam.split('_')[0]}")
    open(f"_breadth_{beta}.txt","a").write("")
print("   demo breadth: "+"  ".join(out))
PY
  free_port
}

arm 1.0 b10
arm 0.7 b07
arm 0.5 b05

echo ""; echo "=================== STRESS COMPARISON ==================="
python3 - <<'PY'
import glob,os,csv
def load(tag):
    fs=glob.glob(f"blend_{tag}_*.csv")
    return list(csv.DictReader(open(max(fs,key=os.path.getmtime)))) if fs else None
def ispass(r): return str(r.get("pass","")).lower() in ("true","1","yes")
def f(x):
    try:return float(x)
    except:return 0.0
for tag,beta in [("b10","1.0"),("b07","0.7"),("b05","0.5")]:
    rows=load(tag)
    if not rows: print(f"beta {beta}: no output"); continue
    core=[r for r in rows if r.get("compound","False")=="False"] or rows
    cp=sum(1 for r in core if ispass(r))
    mech=sum(f(r['mech_acc']) for r in rows)/len(rows)
    fails=sorted({r['category'] for r in rows if not ispass(r)})
    print(f"beta {beta}: core {cp}/{len(core)}  mech {mech:.3f}  fail-cats {fails}")
print("\nPick the LARGEST beta that stays 26/28 AND shows Q5 back near 6 domains.")
PY
echo "Done."
