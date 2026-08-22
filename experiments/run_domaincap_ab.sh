#!/usr/bin/env bash
# ==================================================================
# Domain-cap (MAX_PER_DOMAIN) A/B harness
#   Grounding: docs/research/RESEARCH_ranking_and_corpus_bias_grounding_2026-07-05.md §1
#     "Revised practical upshot" — the injection gate (Branch B) showed real matches
#     land at raw rank 11-38 but the MAX_PER_DOMAIN=3 display cap prunes them before a
#     user sees them; the killed generic reranker is NOT the fix, so try loosening the
#     cap FIRST. This measures that lever against the same 28-test stress yardstick the
#     reranker was judged on, so the two are directly comparable.
#   v1.0 2026-07-05  (modeled on run_stage1_ab.sh)
#
# Arms (all PUZZLE_FUSION=baseline, PUZZLE_RERANK=off — isolate the cap):
#   cap3   : MAX_PER_DOMAIN=3     (current production baseline)
#   cap3b  : MAX_PER_DOMAIN=3     (REPEAT — reproduce-before-believing)
#   cap5   : MAX_PER_DOMAIN=5
#   cap8   : MAX_PER_DOMAIN=8
#   capinf : MAX_PER_DOMAIN=1000  (cap effectively off — upper bound on what the cap costs)
#
# READ-OUT (the tension this resolves):
#   * mech_acc / core_pass RISES with a looser cap AND cross_domain stays high
#       -> the cap was pruning true matches (Branch-B prediction); loosen it.
#   * cross_domain DROPS sharply as cap loosens (one field floods)
#       -> the cap is load-bearing against topical gravity (chemistry, §2); keep it,
#          the fix belongs at the corpus/embedding level, not the display cap.
#
# Usage:  bash experiments/run_domaincap_ab.sh
# Prereq: run from repo root or experiments/; venv auto-activated; .env sourced.
# ==================================================================
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root (script lives in experiments/)

if   [ -d "./venv"  ]; then source ./venv/bin/activate
elif [ -d "./.venv" ]; then source ./.venv/bin/activate
fi
set -a; [ -f .env ] && source <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env); set +a

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PORT=8000
URL="http://localhost:${PORT}"
PING='{"query":"ping","top_k":1}'
WARM='{"query":"gradual stress accumulates until a threshold triggers abrupt failure","top_k":5}'

free_port() { lsof -ti:${PORT} | xargs kill -9 2>/dev/null; sleep 1; }
wait_up() { until curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" >/dev/null 2>&1; do sleep 1; done; }
verify()  { curl -s -X POST "${URL}/query" -H 'content-type: application/json' -d "${PING}" \
            | python3 -c "import sys,json;print('   ACTIVE:',json.load(sys.stdin)['scoring'])"; }

run_arm() {  # $1=label  $2=output-prefix  $3...=ENV assignments
  local label="$1"; local out="$2"; shift 2
  echo ""
  echo "=================================================================="
  echo ">>> ARM: ${label}   (env: $*)"
  echo "=================================================================="
  free_port
  env PUZZLE_REQUIRE_AUTH=off PUZZLE_PRELOAD_EMBED=on "$@" uvicorn server:app --port ${PORT} > "srv_${out}.log" 2>&1 &
  wait_up
  verify
  curl -s --max-time 600 -X POST "${URL}/query" -H 'content-type: application/json' -d "${WARM}" >/dev/null 2>&1
  python eval/stress_test.py --server "${URL}" --categories ABCDEFGH --output "${out}" --quiet
  free_port
}

run_arm "cap3   (baseline, MAX_PER_DOMAIN=3)"     "ab_cap3"   PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_MAX_PER_DOMAIN=3
run_arm "cap3b  (baseline REPEAT)"                "ab_cap3b"  PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_MAX_PER_DOMAIN=3
run_arm "cap5   (MAX_PER_DOMAIN=5)"               "ab_cap5"   PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_MAX_PER_DOMAIN=5
run_arm "cap8   (MAX_PER_DOMAIN=8)"               "ab_cap8"   PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_MAX_PER_DOMAIN=8
run_arm "capinf (MAX_PER_DOMAIN=1000, cap off)"   "ab_capinf" PUZZLE_FUSION=baseline PUZZLE_RERANK=off PUZZLE_MAX_PER_DOMAIN=1000

echo ""
echo "=================================================================="
echo ">>> COMPARISON"
echo "=================================================================="
python3 - <<'PY'
import glob, os, csv
ARMS = [("cap3","ab_cap3"), ("cap3b","ab_cap3b"), ("cap5","ab_cap5"),
        ("cap8","ab_cap8"), ("capinf","ab_capinf")]
def newest(prefix):
    files = glob.glob(f"{prefix}_*.csv")
    return max(files, key=os.path.getmtime) if files else None
def load(prefix):
    f = newest(prefix)
    if not f: return None, []
    with open(f) as fh: return f, list(csv.DictReader(fh))
def fnum(x):
    try: return float(x)
    except: return 0.0
def is_pass(r): return str(r.get("pass","")).strip().lower() in ("true","1","yes")

print(f"{'arm':8} {'core_pass':>9} {'mech':>6} {'abstr':>6} {'xdom':>6}  file")
for label, prefix in ARMS:
    f, rows = load(prefix)
    if not rows:
        print(f"{label:8} {'-- no output --':>9}   (expected {prefix}_*.csv)"); continue
    core = [r for r in rows if r.get("compound","False")=="False"] or rows
    cp   = sum(1 for r in core if is_pass(r))
    mech = sum(fnum(r['mech_acc']) for r in rows)/len(rows)
    ab   = sum(fnum(r['abstraction']) for r in rows)/len(rows)
    xd   = sum(fnum(r['cross_domain']) for r in rows)/len(rows)
    print(f"{label:8} {cp:>4}/{len(core):<4} {mech:6.3f} {ab:6.3f} {xd:6.3f}  {os.path.basename(f)}")

print("\nREAD-OUT (see header):")
print("  mech/core up + xdom flat  -> cap was pruning true matches; loosen it.")
print("  xdom drops as cap loosens -> cap holds back topical gravity; keep it, fix corpus/embedding.")
print("  cap3 vs cap3b must agree (reproducibility guard).")
PY
echo ""
echo "Done. Per-arm outputs: ab_cap3_*, ab_cap3b_*, ab_cap5_*, ab_cap8_*, ab_capinf_*"
