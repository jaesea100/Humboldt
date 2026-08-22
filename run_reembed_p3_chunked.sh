#!/bin/bash
# Runs reembed_p3.py in bounded chunks, one fresh process each.
#
# WHY. Same host pathology run_embed_abstract_chunked.sh exists for: throughput
# decays *within* a process as memory degrades. Measured 2026-07-30 on the
# cross-encoder run, 55s -> 76s -> 261s per 2,000 units in a single process,
# ending in uninterruptible sleep with the model no longer resident. Batching DB
# writes does not help -- round trips were never the cause. The growth is in the
# process, so the fix is to end the process.
#
# reembed_p3.py checkpoints to .reembed_p3_done.json after every batch and
# recomputes its todo list from that file on each invocation, so repeated
# bounded runs advance with no bookkeeping and no double work.
#
# Output goes straight to a log, never through `tail` in a pipeline -- that
# buffers everything until exit and has hidden multi-minute stalls twice here.
#
# Usage:  ./run_reembed_p3_chunked.sh [chunk_size] [max_chunks]

set -u
CHUNK="${1:-1500}"
MAX="${2:-16}"
PY="uv run --project /Users/jacksoncollins/Developer/Mercury python"
cd "$(dirname "$0")" || exit 1
LOG="reembed_p3_run.log"

echo "=== start $(date '+%H:%M:%S') — chunk=$CHUNK max=$MAX" | tee -a "$LOG"

for i in $(seq 1 "$MAX"); do
  free=$(memory_pressure 2>/dev/null | tail -1 | grep -o '[0-9]*%' | tr -d '%')
  disk=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  echo "=== chunk $i/$MAX $(date '+%H:%M:%S') — mem free ${free:-?}%, disk ${disk}GiB" | tee -a "$LOG"

  # BGE-large needs ~1.3GB resident. Starting below that guarantees the
  # thrashing this script exists to avoid, and a stalled process holds memory
  # without doing work.
  if [ -n "$free" ] && [ "$free" -lt 22 ]; then
    echo "  mem below 22% — pausing 120s to let the system recover" | tee -a "$LOG"
    sleep 120
    continue
  fi
  if [ "$disk" -lt 8 ]; then
    echo "  disk below 8GiB — stopping rather than starving swap" | tee -a "$LOG"
    exit 1
  fi

  PYTHONUNBUFFERED=1 $PY reembed_p3.py --limit "$CHUNK" >> "$LOG" 2>&1
  tail -3 "$LOG"

  if grep -q "Nothing to do" "$LOG"; then
    echo "=== complete $(date '+%H:%M:%S') ===" | tee -a "$LOG"
    exit 0
  fi
done
echo "=== stopped after $MAX chunks; re-run to continue ===" | tee -a "$LOG"
