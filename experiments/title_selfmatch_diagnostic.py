#!/usr/bin/env python3
"""
title_selfmatch_diagnostic.py — §2 (professor feedback): exact-title retrieval.

Question: when you search a paper's OWN exact title, does the paper come back
at (or near) the top? A domain expert who pastes a known title expects to find
that paper. The plan (PLAN_professor_physiology_feedback_response_2026-07-10.md
§2) hypothesises three possible causes if it doesn't: the qnorm P3 reroute, the
MAX_PER_DOMAIN cap, or the title just being genuinely far in embedding space.

This script measures it. For each sampled paper it queries /query with the exact
title and records the self-match's fused rank, its per-leg component scores, the
top-1 result, the qnorm family the query routed into, and how many SAME-DOMAIN
papers outranked it (a proxy for domain-cap displacement).

Run it against two server configs to isolate qnorm's contribution:
    # qnorm ON (default, the shipped behaviour)
    PUZZLE_REQUIRE_AUTH=off venv/bin/python -m uvicorn server:app --port 8000 &
    python experiments/title_selfmatch_diagnostic.py --label qnorm_on

    # qnorm OFF
    PUZZLE_REQUIRE_AUTH=off PUZZLE_QNORM=off venv/bin/python -m uvicorn server:app --port 8001 &
    python experiments/title_selfmatch_diagnostic.py --base http://localhost:8001 --label qnorm_off

Later this doubles as a regression check: re-run after any change to server.py's
fusion/qnorm logic or the §2 lexical short-circuit, the same way
eval_gold_benchmark.py gates other retrieval changes.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE = ROOT / "data/runs/archive/title_selfmatch_sample_2026-07-10.json"


def query(base: str, title: str, top_k: int = 50) -> dict:
    body = json.dumps({"query": title, "top_k": top_k, "explain": False}).encode()
    req = urllib.request.Request(
        f"{base}/query", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def run(base: str, sample: list, top_k: int) -> list:
    rows = []
    for i, p in enumerate(sample, 1):
        pid, dom, title = p["paper_id"], p["domain"], p["title"]
        try:
            data = query(base, title, top_k)
        except Exception as e:
            print(f"  ! {pid} query failed: {e}", file=sys.stderr)
            rows.append({**p, "error": str(e)})
            continue
        results = data.get("results", [])
        self_rank = None
        self_scores = {}
        same_domain_above = 0
        for rank, r in enumerate(results, 1):
            if str(r.get("paper_id")) == str(pid):
                self_rank = rank
                self_scores = {
                    "score": r.get("score"),
                    "score_p2": r.get("score_p2"),
                    "score_p3": r.get("score_p3"),
                    "score_causal": r.get("score_causal"),
                }
                break
            if r.get("domain") == dom:
                same_domain_above += 1
        scoring = data.get("scoring", {}) or {}
        top1 = results[0] if results else {}
        rows.append({
            "paper_id": pid,
            "domain": dom,
            "title": title,
            "self_rank": self_rank,          # None => not in top_k
            "self_scores": self_scores,
            "same_domain_above": same_domain_above if self_rank else None,
            "qnorm_family": scoring.get("qnorm_family"),
            "qnorm_phrase": scoring.get("qnorm_phrase"),
            "top1_paper_id": top1.get("paper_id"),
            "top1_domain": top1.get("domain"),
            "top1_title": top1.get("title"),
        })
        if i % 15 == 0:
            print(f"  ... {i}/{len(sample)}")
    return rows


def summarize(label: str, rows: list) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    ranked1 = sum(1 for r in ok if r["self_rank"] == 1)
    top3 = sum(1 for r in ok if r["self_rank"] and r["self_rank"] <= 3)
    top10 = sum(1 for r in ok if r["self_rank"] and r["self_rank"] <= 10)
    found = sum(1 for r in ok if r["self_rank"])
    missing = [r for r in ok if not r["self_rank"]]
    rerouted = sum(1 for r in ok if r["qnorm_family"])
    # of the papers NOT at rank 1, how many had same-domain papers above them
    # (domain-cap / topical-gravity displacement signal)
    displaced = [r for r in ok if r["self_rank"] and r["self_rank"] > 1]
    cap_pressure = sum(1 for r in displaced if (r["same_domain_above"] or 0) >= 3)
    s = {
        "label": label,
        "n": n,
        "rank1_pct": round(100 * ranked1 / n, 1) if n else 0,
        "top3_pct": round(100 * top3 / n, 1) if n else 0,
        "top10_pct": round(100 * top10 / n, 1) if n else 0,
        "found_in_topk_pct": round(100 * found / n, 1) if n else 0,
        "missing_count": len(missing),
        "qnorm_rerouted_count": rerouted,
        "displaced_gt_rank1": len(displaced),
        "displaced_with_ge3_same_domain_above": cap_pressure,
        "missing_examples": [
            {"paper_id": r["paper_id"], "domain": r["domain"],
             "title": r["title"][:70], "qnorm_family": r["qnorm_family"]}
            for r in missing[:12]
        ],
    }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--label", default="run")
    ap.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out-dir", default=str(ROOT / "data/runs"))
    args = ap.parse_args()

    sample = json.load(open(args.sample))
    print(f"[{args.label}] {len(sample)} titles against {args.base} (top_k={args.top_k})")
    t0 = time.time()
    rows = run(args.base, sample, args.top_k)
    summary = summarize(args.label, rows)
    out = Path(args.out_dir) / f"title_selfmatch_{args.label}_2026-07-10.json"
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=2)
    print(f"\n[{args.label}] done in {time.time()-t0:.0f}s -> {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
