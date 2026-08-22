#!/usr/bin/env bash
# ==================================================================
# Full A/B for query-side normalization (PUZZLE_QNORM=family).
#   v1.0 2026-06-08   Spec: PLAN_A2E3G2_fix_2026-06-08.md §4
#
# Arms: ctrl (off) vs family vs family-repeat (reproduce-before-believing).
# Auto-prints: headline table + every test that FLIPPED (fix = fail->pass,
# REGRESSION = pass->fail) so the must-not-regress gate (crack, A1, C2, E2,
# feedback/cat-B collisions) is checked automatically.
#
# Usage:  bash run_qnorm_ab.sh
# Note: qnorm calls DeepSeek once per query (classify) -> a bit slower.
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

run_arm(){  # $1=label $2=out $3..=ENV
  local label="$1"; local out="$2"; shift 2
  echo ""; echo ">>> ARM ${label}"
  free_port
  env "$@" uvicorn server:app --port ${PORT} > "srv_${out}.log" 2>&1 &
  wait_up
  curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
    | python3 -c "import sys,json;s=json.load(sys.stdin)['scoring'];print('   ACTIVE qnorm=%s'%s.get('qnorm_mode'))"
  python eval/stress_test.py --server "${URL}" --categories ABCDEFGH --output "${out}" --quiet
  free_port
}

run_arm "ctrl (qnorm off)"      "qab_ctrl"  PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_QNORM=off
run_arm "qnorm=family"          "qab_fam"   PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_QNORM=family
run_arm "qnorm=family (repeat)" "qab_fam2"  PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_QNORM=family

echo ""; echo "=================== COMPARISON ==================="
python3 - <<'PY'
import glob,os,csv
def load(p):
    fs=glob.glob(p+"_*.csv")
    if not fs: return None
    return list(csv.DictReader(open(max(fs,key=os.path.getmtime))))
def ispass(r): return str(r.get("pass","")).lower() in ("true","1","yes")
def f(x):
    try:return float(x)
    except:return 0.0
ARMS=[("ctrl","qab_ctrl"),("family","qab_fam"),("family2","qab_fam2")]
data={k:load(p) for k,p in ARMS}
print(f"{'arm':9} {'core_pass':>9} {'mech':>6} {'abstr':>6} {'xdom':>6}")
for k,_ in ARMS:
    rows=data[k]
    if not rows: print(f"{k:9} -- no output --"); continue
    core=[r for r in rows if r.get("compound","False")=="False"] or rows
    cp=sum(1 for r in core if ispass(r))
    mech=sum(f(r['mech_acc']) for r in rows)/len(rows)
    ab=sum(f(r['abstraction']) for r in rows)/len(rows)
    xd=sum(f(r['cross_domain']) for r in rows)/len(rows)
    print(f"{k:9} {cp:>4}/{len(core):<4} {mech:6.3f} {ab:6.3f} {xd:6.3f}")

ctrl=data["ctrl"]; fam=data["family"]
if ctrl and fam:
    cmap={r['query'][:50]:r for r in ctrl}
    fmap={r['query'][:50]:r for r in fam}
    fixes=[]; regs=[]
    for q,c in cmap.items():
        fr=fmap.get(q)
        if not fr: continue
        if not ispass(c) and ispass(fr): fixes.append((c,fr))
        if ispass(c) and not ispass(fr): regs.append((c,fr))
    print("\nFIXED (fail -> pass):")
    for c,fr in fixes: print(f"  + [{c['category']}] {c['query'][:60]}")
    if not fixes: print("  (none)")
    print("\nREGRESSED (pass -> fail)  <-- the gate:")
    for c,fr in regs: print(f"  - [{c['category']}] {c['query'][:60]}  ({fr.get('failures','')})")
    if not regs: print("  (none)  <-- good")

# reproducibility check
if data["family"] and data["family2"]:
    a={r['query'][:50]:ispass(r) for r in data["family"]}
    b={r['query'][:50]:ispass(r) for r in data["family2"]}
    diff=[q for q in a if q in b and a[q]!=b[q]]
    print(f"\nreproducibility: {'IDENTICAL pass-set' if not diff else 'DIFFERS on '+str(len(diff))+' tests (nondeterminism!)'}")
PY
echo ""
echo "Decision: ship if A2/G2 fixed, NO regressions, family==family2. E3 (label dispute) may stay failed."
