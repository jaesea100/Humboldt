#!/usr/bin/env bash
# ==================================================================
# Stage-1 Reranker A/B harness
#   Spec: STAGE1_reranker_spec_2026-06-08.md  (§8 validation, §10 commands)
#   v1.0 2026-06-08
#
# Runs four arms against the local server and prints one comparison table:
#   ctrl    : PUZZLE_RERANK=off                     (control = current baseline)
#   rr_a10  : cross_encoder, alpha=1.0  (pure rerank)
#   rr_a10b : cross_encoder, alpha=1.0  (REPEAT — reproduce-before-believing)
#   rr_a07  : cross_encoder, alpha=0.7  (blend)
#
# Honors the project methodology: frees port 8000 each arm, verifies the live
# `scoring` block before trusting a run, warms the reranker so the first stress
# query doesn't time out on the model download, and requires a repeat of the
# main treatment arm.
#
# Usage:   bash run_stage1_ab.sh
# Prereq:  run from the puzzle/ dir, with the same Python env you normally use
#          to start the server (venv auto-activated below if ./venv or ./.venv
#          exists). .env is sourced so the stress test inherits SUPABASE_* keys.
# Note:    first rerank arm downloads BAAI/bge-reranker-v2-m3 (~2.2GB) once.
#          Override with:  export PUZZLE_RERANK_MODEL=<smaller-cross-encoder>
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root (script lives in experiments/)

# --- environment ---------------------------------------------------
if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
# Source only valid KEY=VALUE lines so a stray line in .env can't error.
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a   # SUPABASE_* / DEEPSEEK_* for stress process

PORT=8000
URL="http://localhost:${PORT}"
PING='{"query":"ping","top_k":1}'
WARM='{"query":"gradual stress accumulates until a threshold triggers abrupt failure","top_k":5}'

free_port() { lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }

wait_up() {
  until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do
    sleep 1
  done
}

verify() {  # prints the live scoring block so we KNOW which config we measured
  curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
    | python3 -c "import sys,json;print('   ACTIVE:',json.load(sys.stdin)['scoring'])"
}

run_arm() {  # $1=label  $2=output-prefix  $3...=ENV assignments
  local label="$1"; local out="$2"; shift 2
  echo ""
  echo "=================================================================="
  echo ">>> ARM: ${label}   (env: $*)"
  echo "=================================================================="
  free_port
  env "$@" uvicorn server:app --port ${PORT} > "srv_${out}.log" 2>&1 &
  wait_up
  verify
  # Warm the reranker (first call lazy-loads / downloads the cross-encoder).
  # 600s curl timeout so a cold model download doesn't abort the run.
  curl -s --max-time 600 -X POST "${URL}/query" -H 'content-type: application/json' -d "${WARM}" >/dev/null 2>&1
  python eval/stress_test.py --server "${URL}" --categories ABCDEFGH --output "${out}" --quiet
  free_port
}

# --- arms ----------------------------------------------------------
run_arm "ctrl  (baseline, rerank off)"        "ab_ctrl"    PUZZLE_FUSION=baseline PUZZLE_RERANK=off
run_arm "rr_a10 (cross_encoder, alpha=1.0)"   "ab_rr_a10"  PUZZLE_FUSION=baseline PUZZLE_RERANK=cross_encoder PUZZLE_RERANK_ALPHA=1.0
run_arm "rr_a10b(cross_encoder, alpha=1.0 #2)" "ab_rr_a10b" PUZZLE_FUSION=baseline PUZZLE_RERANK=cross_encoder PUZZLE_RERANK_ALPHA=1.0
run_arm "rr_a07 (cross_encoder, alpha=0.7)"   "ab_rr_a07"  PUZZLE_FUSION=baseline PUZZLE_RERANK=cross_encoder PUZZLE_RERANK_ALPHA=0.7

# --- comparison ----------------------------------------------------
echo ""
echo "=================================================================="
echo ">>> COMPARISON"
echo "=================================================================="
python3 - <<'PY'
import glob, os, csv

ARMS = [("ctrl","ab_ctrl"), ("rr_a10","ab_rr_a10"),
        ("rr_a10b","ab_rr_a10b"), ("rr_a07","ab_rr_a07")]

def newest(prefix):
    files = glob.glob(f"{prefix}_*.csv")
    return max(files, key=os.path.getmtime) if files else None

def load(prefix):
    f = newest(prefix)
    if not f: return None, []
    with open(f) as fh:
        return f, list(csv.DictReader(fh))

def fnum(x):
    try: return float(x)
    except: return 0.0

def is_pass(r):
    return str(r.get("pass","")).strip().lower() in ("true","1","yes")

print(f"{'arm':8} {'core_pass':>9} {'mech':>6} {'abstr':>6} {'xdom':>6}  file")
rowcache = {}
for label, prefix in ARMS:
    f, rows = load(prefix)
    rowcache[label] = rows
    if not rows:
        print(f"{label:8} {'-- no output --':>9}   (expected {prefix}_*.csv)")
        continue
    core = [r for r in rows if r.get("compound","False")=="False"] or rows
    cp   = sum(1 for r in core if is_pass(r))
    mech = sum(fnum(r['mech_acc']) for r in rows)/len(rows)
    ab   = sum(fnum(r['abstraction']) for r in rows)/len(rows)
    xd   = sum(fnum(r['cross_domain']) for r in rows)/len(rows)
    print(f"{label:8} {cp:>4}/{len(core):<4} {mech:6.3f} {ab:6.3f} {xd:6.3f}  {os.path.basename(f)}")

# Focused view: the cascade-target tests (A2/E3 live here) and category G (G2).
print("\n--- mech_acc on the tests that matter (cascade target + category G) ---")
hdr = "{:54} {:>7} {:>7} {:>7} {:>7}".format("query (truncated)","ctrl","a1.0","a1.0b","a0.7")
print(hdr)
base_rows = rowcache.get("ctrl") or []
def find(rows, q):
    for r in rows:
        if r.get("query","")[:40] == q[:40]:
            return r
    return None
focus = [r for r in base_rows
         if r.get("target")=="cascading_amplification" or r.get("category")=="G"]
for fr in focus:
    q = fr.get("query","")
    cells = []
    for label in ("ctrl","rr_a10","rr_a10b","rr_a07"):
        m = find(rowcache.get(label) or [], q)
        cells.append(f"{fnum(m['mech_acc']):.2f}" if m else "  -")
    flag = "" if fnum(fr['mech_acc'])>=0.7 else "  <-- fails baseline"
    print("{:54} {:>7} {:>7} {:>7} {:>7}{}".format(q[:54], *cells, flag))

print("\nREAD-OUT GUIDE (from spec §9):")
print("  * cascade tests move >=0.70 AND xdom stays ~0.99  -> ranking was the problem; reranker helps.")
print("  * cascade tests move but xdom drops               -> reranker leaking domain signal; tighten neutral text.")
print("  * cascade tests don't move at all                 -> signal absent from neutral repr; escalate to Stage 2.")
print("  * rr_a10 vs rr_a10b should agree (reproducibility); D3/H7 stay failed (corpus gaps, out of scope).")
PY
echo ""
echo "Done. Per-arm full outputs: ab_ctrl_*.json/.csv, ab_rr_a10_*, ab_rr_a10b_*, ab_rr_a07_*"
