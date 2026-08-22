#!/bin/bash
# Runs embed_abstract.py in bounded chunks, one fresh process each.
#
# WHY. A single long run degrades itself: measured 2026-07-29, it started at 73%
# system memory free and 110 papers/min, and fell to 17% free and 53/min before
# entering uninterruptible sleep (stat=UN, RSS 3MB -- the model no longer
# resident). Batching the DB writes did not help, which ruled out round trips as
# the cause. The growth is in the process, so the fix is to end the process.
#
# embed_abstract.py recomputes its own todo list from the database on every
# invocation, so repeated bounded runs advance naturally with no bookkeeping and
# no risk of double-work.
#
# Usage:  ./run_embed_abstract_chunked.sh [chunk_size] [max_chunks]

set -u
CHUNK="${1:-1500}"
MAX="${2:-20}"
PY="uv run --project /Users/jacksoncollins/Developer/Mercury python"
cd "$(dirname "$0")" || exit 1

for i in $(seq 1 "$MAX"); do
  free=$(memory_pressure 2>/dev/null | tail -1 | grep -o '[0-9]*%' | tr -d '%')
  echo "=== chunk $i/$MAX — memory free: ${free:-?}% ==="

  # Refuse to start a chunk with too little headroom. BGE-large needs ~1.3GB
  # resident; starting below that guarantees the thrashing this script exists
  # to avoid, and a stalled process holds memory without doing work.
  if [ -n "$free" ] && [ "$free" -lt 25 ]; then
    echo "  memory below 25% — pausing 120s to let the system recover"
    sleep 120
    continue
  fi

  out=$($PY embed_abstract.py --limit "$CHUNK" 2>&1 | tail -3)
  echo "$out"
  if echo "$out" | grep -q "Nothing to do"; then
    echo "=== complete ==="
    exit 0
  fi
done
echo "=== stopped after $MAX chunks; re-run to continue ==="
