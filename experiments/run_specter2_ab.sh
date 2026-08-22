#!/usr/bin/env bash
# ==================================================================
# SPECTER2 Embedding A/B harness
#   Plan: docs/superpowers/plans/2026-07-01-specter2-embedding-migration.md
#
# Runs three arms against the local server and prints one comparison table:
#   ctrl        : PUZZLE_EMBED_MODEL=bge_large  (control = current production)
#   specter2    : PUZZLE_EMBED_MODEL=specter2
#   specter2_b  : PUZZLE_EMBED_MODEL=specter2   (REPEAT — reproduce-before-believing)
#
# Same methodology as run_stage1_ab.sh: frees port 8000 each arm, warms the
# model so the first stress query doesn't time out on first-load, requires
# reproducing the treatment arm before trusting the result.
#
# Auth note: server.py's PUZZLE_REQUIRE_AUTH gate (075b853, P0 security fix)
# defaults ON and blocks /query* without a bearer token. stress_test.py sends
# no auth header, so each arm sets PUZZLE_REQUIRE_AUTH=off — the documented
# local-dev escape hatch (server.py ~line 117-121). This only affects the
# ephemeral local server processes this script starts and kills.
#
# Usage:   bash experiments/run_specter2_ab.sh
# Prereq:  run from the puzzle/ dir; migrations 006 and 007 applied;
#          embed_specter2_backfill.py already run to completion.
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a

PORT=8000
URL="http://localhost:${PORT}"
WARM='{"query":"gradual stress accumulates until a threshold triggers abrupt failure","top_k":5}'

free_port() { lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }

wait_up() {
  until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${WARM}" >/dev/null 2>&1; do
    sleep 1
  done
}

run_arm() {
  local name="$1" embed_model="$2"
  free_port
  echo "=== arm: $name (PUZZLE_EMBED_MODEL=$embed_model, PUZZLE_REQUIRE_AUTH=off) ==="
  PUZZLE_EMBED_MODEL="$embed_model" PUZZLE_REQUIRE_AUTH=off nohup uvicorn server:app --port "$PORT" --log-level warning > "/tmp/specter2_ab_${name}.log" 2>&1 &
  wait_up
  # Warm the model (specter2 lazily loads its transformer+adapter on first query,
  # unlike bge_large which is preloaded at server boot). 600s curl timeout so a
  # cold model load doesn't abort the run.
  curl -s --max-time 600 -X POST "${URL}/query" -H "content-type: application/json" -d "$WARM" > /dev/null
  python eval/stress_test.py --server "$URL" --categories ABCDEFGH | tee "/tmp/specter2_ab_${name}_stress.txt"
  free_port
}

run_arm "ctrl" "bge_large"
run_arm "specter2" "specter2"
run_arm "specter2_b" "specter2"

echo ""
echo "=== SUMMARY (grep the pass-rate / mechanism-accuracy line from each log) ==="
for f in /tmp/specter2_ab_ctrl_stress.txt /tmp/specter2_ab_specter2_stress.txt /tmp/specter2_ab_specter2_b_stress.txt; do
  echo "--- $f ---"
  grep -iE "core|mechanism.accuracy|pass" "$f" | tail -5
done
