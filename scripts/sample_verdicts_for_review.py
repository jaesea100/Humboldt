#!/usr/bin/env python3
"""
sample_verdicts_for_review.py — human spot-check of the LLM relevance judge (parallel, non-blocking
guardrail for PLAN_ml_relevance_gate).

The Phase 2 classifier distills DeepSeek's YES/NO relevance verdict, not an independent ground truth
of mechanism-richness — so it inherits any systematic bias the judge has. This is the same guardrail
the judge-verdict-flywheel memory flagged as required-not-optional and that was never scheduled: take
a small stratified sample of the logged verdicts, have a human label them blind, and measure
human↔LLM agreement (Cohen's κ) BEFORE the gate goes into a real re-ingest. Cheap to do now, much
harder to untangle after a bootstrapping loop.

This script only SAMPLES and SCORES. It never fills in the human column — that's the human's job
(roadmap guardrail: no LLM generates the gold labels).

Usage:
  # 1. draw a blind review sheet (LLM verdict hidden in a separate key file):
  venv/bin/python scripts/sample_verdicts_for_review.py --sample --per-cell 25 \
      --out data/runs/verdict_review_2026-07-06.csv
  # 2. a human fills the `human_verdict` column (YES/NO) in the CSV.
  # 3. score human vs LLM agreement:
  venv/bin/python scripts/sample_verdicts_for_review.py --score \
      --review data/runs/verdict_review_2026-07-06.csv
"""
import os
import sys
import csv
import argparse
import sqlite3
import random

LOG_PATH = os.getenv("PUZZLE_RELEVANCE_LOG_PATH",
                     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "data", "relevance_verdicts.sqlite"))
WEAK_DOMAINS = ["economics", "materials_science", "mechanical_engineering"]


def sample(per_cell, out, seed=0):
    """Stratified blind sample: per_cell rows for each (domain, YES) and (domain, NO). The LLM verdict
    is written to a separate .key.csv so the human labels blind; the review CSV has an empty column."""
    random.seed(seed)
    con = sqlite3.connect(LOG_PATH)
    rows = []
    for domain in WEAK_DOMAINS:
        for passed in (1, 0):
            cand = con.execute(
                "select paper_id, domain, title, abstract, passed from relevance_verdicts "
                "where errored=0 and domain=? and passed=?", (domain, passed)).fetchall()
            # dedup by paper_id
            seen, uniq = set(), []
            for r in cand:
                if r[0] in seen:
                    continue
                seen.add(r[0]); uniq.append(r)
            random.shuffle(uniq)
            rows.extend(uniq[:per_cell])
    con.close()
    random.shuffle(rows)  # mix domains/verdicts so the human can't pattern-match

    key_path = out.replace(".csv", "") + ".key.csv"
    with open(out, "w", newline="") as f, open(key_path, "w", newline="") as kf:
        w = csv.writer(f); kw = csv.writer(kf)
        w.writerow(["review_id", "domain", "title", "abstract", "human_verdict(YES/NO)", "notes"])
        kw.writerow(["review_id", "llm_verdict"])
        for i, (pid, domain, title, abstract, passed) in enumerate(rows):
            w.writerow([i, domain, title or "", abstract or "", "", ""])
            kw.writerow([i, "YES" if passed else "NO"])
    print(f"Wrote {len(rows)} blind review rows to {out}")
    print(f"LLM answer key (do not open until after labeling): {key_path}")
    print("Fill the human_verdict column (YES/NO), then re-run with --score --review <that csv>.")


def score(review):
    """Compute human↔LLM agreement (Cohen's κ + raw agreement, plus a per-class breakdown)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_mechanism_metrics import cohen_kappa

    key_path = review.replace(".csv", "") + ".key.csv"
    key = {}
    with open(key_path) as kf:
        for row in csv.DictReader(kf):
            key[row["review_id"]] = row["llm_verdict"].strip().upper()

    human, llm, skipped = [], [], 0
    with open(review) as f:
        for row in csv.DictReader(f):
            hv = (row.get("human_verdict(YES/NO)") or "").strip().upper()
            if hv not in ("YES", "NO"):
                skipped += 1
                continue
            human.append(hv); llm.append(key.get(row["review_id"], ""))

    n = len(human)
    if n == 0:
        sys.exit("No labeled rows found — fill the human_verdict column with YES/NO first.")
    agree = sum(1 for h, l in zip(human, llm) if h == l) / n
    kappa = cohen_kappa(human, llm)
    # confusion
    both_yes = sum(1 for h, l in zip(human, llm) if h == "YES" and l == "YES")
    h_yes_l_no = sum(1 for h, l in zip(human, llm) if h == "YES" and l == "NO")
    h_no_l_yes = sum(1 for h, l in zip(human, llm) if h == "NO" and l == "YES")
    both_no = sum(1 for h, l in zip(human, llm) if h == "NO" and l == "NO")
    print(f"Labeled rows: {n} (skipped {skipped} unlabeled)")
    print(f"Raw agreement: {agree:.1%}")
    print(f"Cohen's kappa (human vs LLM): {kappa:.3f}")
    print(f"  human=YES & llm=YES : {both_yes}")
    print(f"  human=YES & llm=NO  : {h_yes_l_no}   (LLM missed a relevant paper)")
    print(f"  human=NO  & llm=YES : {h_no_l_yes}   (LLM over-accepted)")
    print(f"  human=NO  & llm=NO  : {both_no}")
    if kappa < 0.6:
        print("\n⚠ κ < 0.6 — the LLM judge disagrees with the human enough that distilling it is "
              "risky. Revisit the relevance prompt before making the classifier load-bearing.")


def main():
    ap = argparse.ArgumentParser(description="Human spot-check of the LLM relevance judge.")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--per-cell", type=int, default=25, help="rows per (domain, verdict) cell")
    ap.add_argument("--out", default="data/runs/verdict_review.csv")
    ap.add_argument("--review", help="filled review CSV to score")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.sample:
        sample(args.per_cell, args.out, args.seed)
    elif args.score:
        if not args.review:
            sys.exit("--score needs --review <csv>")
        score(args.review)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
