"""
test_score_degeneracy.py — regression guard for the "0.45 tie".

Background: each retrieval leg returns only its own top-k, and fuse_scores
imputes 0 for a leg a paper missed. Because P3 vectors are collapsed to one
shared phrase per family, P3-only cross-domain hits used to land on an
IDENTICAL fused score (e.g. seven results all at 0.4500). That is a scoring
degeneracy, not a ranking — there is no signal to order within a family.

This test posts the cross-domain bridge queries to a running server and asserts
that no two results in a response share an identical fused score (to 4 dp).
It is the automated catch for that degeneracy ever returning.

Expectations:
  * PUZZLE_FILL_LEGS=on  -> should PASS (backfill breaks the ties).
  * PUZZLE_FILL_LEGS=off -> EXPECTED to FAIL on cross-domain queries; that is
    the bug this guard exists to flag. Run the server with the flag on.

Usage:
    uvicorn server:app --port 8000            # (with PUZZLE_FILL_LEGS=on)
    python test_score_degeneracy.py --server http://localhost:8000

Exit code 0 = all queries clean; 1 = a tie (or a server problem) was found.
"""

import sys
import json
import argparse
from collections import Counter

try:
    import httpx as _http   # matches the repo's client
    def _post(url, payload): return _http.post(url, json=payload, timeout=30.0).json()
except Exception:                                   # pragma: no cover
    import requests as _http
    def _post(url, payload): return _http.post(url, json=payload, timeout=30.0).json()

# The cross-domain bridge questions (roadmap §8) — these produce the mixed-family
# pools where the tie surfaced. A couple of single-domain queries for contrast.
QUERIES = [
    "How do small local changes amplify into system-wide consequences through a chain of indirect effects?",
    "When does gradual stress accumulation cause a sudden, irreversible failure?",
    "How does a system stay stable when it is constantly perturbed?",
    "What makes a process spread through a medium driven by a gradient?",
    "What lets a system adapt its internal structure under repeated pressure?",
    "How does a crack grow under cyclic stress until the material fails?",
]

ROUND = 4   # fuse_scores / enrich round to 4 dp; compare at the same precision


def check_query(server, query, top_k):
    payload = {"query": query, "top_k": top_k, "explain": False}
    data = _post(f"{server}/query", payload)
    results = data.get("results", [])
    scoring = data.get("scoring", {})
    scores = [round(float(r.get("score", 0.0)), ROUND) for r in results]
    counts = Counter(scores)
    dups = {s: c for s, c in counts.items() if c > 1}
    ok = not dups
    return ok, {
        "n": len(results),
        "distinct": len(set(scores)),
        "dups": dups,
        "fill_legs": scoring.get("fill_legs"),
        "qnorm": scoring.get("qnorm_mode"),
        "preset": scoring.get("preset"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    print(f"degeneracy guard → {args.server} (top_k={args.top_k})\n")
    failures = 0
    flagged_mode = None
    for q in QUERIES:
        try:
            ok, info = check_query(args.server, q, args.top_k)
        except Exception as e:
            print(f"  ERROR  {q[:60]!r}: {e}")
            failures += 1
            continue
        flagged_mode = info["fill_legs"]
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        detail = f"{info['distinct']}/{info['n']} distinct"
        if info["dups"]:
            detail += f" — ties: {info['dups']}"
        print(f"  {status}  {detail:38s}  {q[:54]}")

    print()
    print(f"fill_legs={flagged_mode}  →  {len(QUERIES) - failures}/{len(QUERIES)} clean")
    if failures:
        if flagged_mode is False:
            print("NOTE: fill_legs is OFF — ties are expected. Re-run with "
                  "PUZZLE_FILL_LEGS=on uvicorn server:app ...")
        print("RESULT: FAIL")
        sys.exit(1)
    print("RESULT: PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
