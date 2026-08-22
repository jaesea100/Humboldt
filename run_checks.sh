#!/usr/bin/env bash
# ==================================================================
# One-command health gate: stress suite + score-degeneracy guard.
#   v1.0 2026-06-09  initial
#   v1.1 2026-08-22  paths updated: stress suite moved to eval/, degeneracy
#                    guard moved to scripts/ (repo reorganisation)
#
# Boots the server with the SHIPPED defaults (so PUZZLE_TIEBREAK=on),
# verifies the live scoring block, runs the 28-test stress suite, then
# runs the degeneracy guard (asserts no tied/identical fused scores).
#
# Verdict = guard PASS (hard gate) AND stress core pass-rate >= MIN_CORE.
# Use before shipping any retrieval/scoring change, or in CI.
#
# Usage:  bash run_checks.sh
#         MIN_CORE=24 bash run_checks.sh          # override the floor
#         bash run_checks.sh PUZZLE_TIEBREAK=off  # extra env passthrough
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")"
if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a

# Export any KEY=VAL passthrough args so BOTH the server AND the python stress
# harness see them — the harness reads PUZZLE_CASCADE_DECOMP to expect the cascade
# subclasses and remap the cascade-targeted tests. Non KEY=VAL args fall through
# to env "$@" on the uvicorn line below.
for arg in "$@"; do case "$arg" in *=*) export "$arg";; esac; done

PORT=8000; URL="http://localhost:${PORT}"
PING='{"query":"ping","top_k":1}'
MIN_CORE="${MIN_CORE:-24}"          # core headline floor (baseline = 24/25)
OUT="checks_$(date +%s)"
free_port(){ lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }
wait_up(){ until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do sleep 1; done; }

echo ">>> booting server (shipped defaults + any passthrough: $*)"
free_port
env "$@" uvicorn server:app --port ${PORT} > "srv_${OUT}.log" 2>&1 &
wait_up
echo -n "    live scoring: "
curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
  | python3 -c "import sys,json;s=json.load(sys.stdin)['scoring'];print('qnorm=%s fusion=%s tiebreak=%s cascade_decomp=%s'%(s.get('qnorm_mode'),s.get('preset'),s.get('tiebreak'),s.get('cascade_decomp')))"

echo ""; echo ">>> [1/2] stress suite"
python eval/stress_test.py --server "${URL}" --categories ABCDEFGH --output "${OUT}" | tail -8

echo ""; echo ">>> [2/2] degeneracy guard"
python scripts/test_score_degeneracy.py --server "${URL}"
GUARD=$?

free_port

# ---- combined verdict ----
CORE=$(python3 - "$OUT" <<'PY'
import glob,os,csv,sys
fs=glob.glob(sys.argv[1]+"_*.csv")
if not fs: print("0/0"); sys.exit()
rows=list(csv.DictReader(open(max(fs,key=os.path.getmtime))))
core=[r for r in rows if r.get("compound","False")=="False"] or rows
cp=sum(1 for r in core if str(r.get("pass","")).lower() in ("true","1","yes"))
print(f"{cp}/{len(core)}")
PY
)
CORE_PASS="${CORE%%/*}"

echo ""; echo "=================== VERDICT ==================="
echo "  stress core pass : ${CORE}   (floor ${MIN_CORE})"
echo "  degeneracy guard : $([ $GUARD -eq 0 ] && echo PASS || echo FAIL)"
if [ "$GUARD" -eq 0 ] && [ "${CORE_PASS:-0}" -ge "$MIN_CORE" ]; then
  echo "  RESULT: PASS"; exit 0
else
  echo "  RESULT: FAIL"; exit 1
fi
