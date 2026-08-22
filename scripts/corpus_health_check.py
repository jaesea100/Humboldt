#!/usr/bin/env python3
"""
corpus_health_check.py — one-shot standing dashboard of corpus/label health.

Created 2026-07-06 (PLAN_corpus_test_and_tweak_roadmap_2026-07-06.md Task E). Consolidates the
one-off SQL that every diagnostic this session ran by hand (purity, bridge-reach, phrase-diversity
ratio, family x domain grid, topical-gravity skew) into a single script, so every future
corpus/phrase/ingestion change (the roadmap's Tasks A-C) gets checked against the *same* baseline
instead of hand-written queries each time.

Read-only. It pages the raw rows through PostgREST (the same client ingest.py uses) and computes
every aggregate in Python — deliberately NO new DB function / RPC / DDL, so running this never
touches production schema or data.

Reproduces:
  * PLAN_evaluation_and_corpus_next_steps_2026-07-05.md §5 Metric 2 — per-domain purity
    (pct_mechanism_rich) + families_touched.
  * §5 Metric 1 — per-family bridge reach (domains_spanned) + paper count.
  * PLAN_threshold_and_resopt_phrase_hygiene / roadmap §0 — phrase-diversity per family
    (papers / distinct canonical_sentence_p3).
  * A cheap standing proxy for experiments/recall_probe.py's domain_skew: per-family
    topical-gravity = share of the family owned by its single largest domain (no judge run needed).

Usage:
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # not required here, but keep the habit
  venv/bin/python -u scripts/corpus_health_check.py
  venv/bin/python -u scripts/corpus_health_check.py --json data/runs/corpus_health_<date>.json
"""
import os
import sys
import json
import argparse
from collections import defaultdict, Counter

from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

# The four domains Task A's include-gate targets, so the dashboard flags their purity explicitly.
TASK_A_DOMAINS = {"economics", "materials_science", "mechanical_engineering", "structural_mechanics"}
PURITY_TARGET = 90.0  # Part A goal: the four low-purity domains climb toward ~90% mechanism-rich.


def _page(table, columns):
    """Page every row of `table` (PostgREST caps unranged reads at 1000). Read-only."""
    rows = []
    offset = 0
    while True:
        batch = supabase.table(table).select(columns).range(offset, offset + 999).execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return rows


def load():
    print("Loading rows (papers, pass_2, pass_3) …", file=sys.stderr)
    papers = _page("papers", "paper_id,domain")
    pass3 = _page("pass_3", "paper_id,mechanism_family,canonical_sentence_p3")
    pass2 = _page("pass_2", "paper_id,mechanism_types")
    return papers, pass2, pass3


def compute(papers, pass2, pass3):
    domain_of = {p["paper_id"]: p["domain"] for p in papers}
    fam_of = {r["paper_id"]: r["mechanism_family"] for r in pass3}
    phrase_of = {r["paper_id"]: r["canonical_sentence_p3"] for r in pass3}

    # Metric 2 — per-domain purity.
    dom_papers = Counter(p["domain"] for p in papers)
    dom_p3 = Counter(domain_of[pid] for pid in fam_of if pid in domain_of)
    dom_fams = defaultdict(set)
    for pid, fam in fam_of.items():
        if pid in domain_of:
            dom_fams[domain_of[pid]].add(fam)
    purity = []
    for dom in sorted(dom_papers, key=lambda d: 100.0 * dom_p3[d] / dom_papers[d]):
        purity.append({
            "domain": dom, "papers": dom_papers[dom],
            "pct_mechanism_rich": round(100.0 * dom_p3[dom] / dom_papers[dom], 1),
            "families_touched": len(dom_fams[dom]),
        })

    # Metric 1 + phrase-diversity + topical-gravity, per family.
    fam_papers = Counter(fam_of.values())
    fam_domains = defaultdict(set)
    fam_phrases = defaultdict(set)
    fam_dom_counts = defaultdict(Counter)
    for pid, fam in fam_of.items():
        dom = domain_of.get(pid)
        if dom is None:
            continue
        fam_domains[fam].add(dom)
        fam_dom_counts[fam][dom] += 1
        fam_phrases[fam].add(phrase_of.get(pid))
    families = []
    for fam in sorted(fam_papers, key=lambda f: fam_papers[f], reverse=True):
        n = fam_papers[fam]
        distinct_phrases = len(fam_phrases[fam])
        top_dom, top_n = fam_dom_counts[fam].most_common(1)[0]
        families.append({
            "family": fam, "papers": n,
            "domains_spanned": len(fam_domains[fam]),
            "distinct_p3_phrases": distinct_phrases,
            "papers_per_phrase": round(n / distinct_phrases, 1) if distinct_phrases else None,
            "top_domain": top_dom,
            "top_domain_share_pct": round(100.0 * top_n / n, 1),
        })

    # Thin family x domain cells (candidate ingestion targets, roadmap Task C).
    all_domains = set(dom_papers)
    thin_cells = []
    for fam in fam_papers:
        for dom in all_domains:
            cnt = fam_dom_counts[fam].get(dom, 0)
            if cnt <= 5:
                thin_cells.append({"family": fam, "domain": dom, "n": cnt})
    thin_cells.sort(key=lambda c: (c["family"], c["n"]))

    # resopt mechanism_types breakdown (roadmap Task B): how much of the family lacks a
    # resource_allocation tag — the number that sizes any pass_3 boundary-rule reclassification.
    resopt_ids = {pid for pid, fam in fam_of.items() if fam == "resource_constrained_optimization"}
    mt_of = {r["paper_id"]: (r["mechanism_types"] or []) for r in pass2}
    resopt_total = 0
    resopt_no_res_alloc = 0
    mt_counter = Counter()
    for pid in resopt_ids:
        mts = mt_of.get(pid, [])
        resopt_total += 1
        if "resource_allocation" not in mts:
            resopt_no_res_alloc += 1
        for mt in mts:
            mt_counter[mt] += 1
    resopt = {
        "family_papers": resopt_total,
        "pct_lacking_resource_allocation": round(100.0 * resopt_no_res_alloc / resopt_total, 1) if resopt_total else None,
        "mechanism_type_breakdown": [
            {"mechanism_type": mt, "papers": c,
             "pct_of_family": round(100.0 * c / resopt_total, 1) if resopt_total else None}
            for mt, c in mt_counter.most_common(8)
        ],
    }

    return {"purity": purity, "families": families, "thin_cells": thin_cells, "resopt": resopt}


def render(report):
    p = print
    p("\n" + "=" * 78)
    p("CORPUS HEALTH CHECK")
    p("=" * 78)

    p("\n── Metric 2: per-domain purity (pct_mechanism_rich) ──"
      f"  [Task-A targets flagged ⚑, goal ≥{PURITY_TARGET:.0f}%]")
    p(f"  {'domain':<24}{'papers':>8}{'pct_mech_rich':>15}{'families':>10}")
    for r in report["purity"]:
        flag = " ⚑" if r["domain"] in TASK_A_DOMAINS and r["pct_mechanism_rich"] < PURITY_TARGET else ""
        p(f"  {r['domain']:<24}{r['papers']:>8}{r['pct_mechanism_rich']:>14.1f}%"
          f"{r['families_touched']:>10}{flag}")

    p("\n── Metric 1 + phrase-diversity + topical-gravity, per family ──")
    p(f"  {'family':<38}{'papers':>7}{'doms':>5}{'phrases':>8}{'p/phrase':>10}   {'top-domain (share)':<28}")
    for r in report["families"]:
        ppp = f"{r['papers_per_phrase']:.1f}" if r["papers_per_phrase"] is not None else "—"
        top = f"{r['top_domain']} {r['top_domain_share_pct']}%"
        p(f"  {r['family']:<38}{r['papers']:>7}{r['domains_spanned']:>5}"
          f"{r['distinct_p3_phrases']:>8}{ppp:>10}   {top:<28}")

    p("\n── Thin family×domain cells (n≤5) — candidate ingestion targets (Task C) ──")
    if not report["thin_cells"]:
        p("  (none)")
    else:
        for c in report["thin_cells"]:
            p(f"  {c['family']:<40}{c['domain']:<24}{c['n']:>4}")

    r = report["resopt"]
    p("\n── resource_constrained_optimization label breakdown (Task B) ──")
    p(f"  family papers: {r['family_papers']}   "
      f"lacking resource_allocation tag: {r['pct_lacking_resource_allocation']}%")
    for b in r["mechanism_type_breakdown"]:
        p(f"    {b['mechanism_type']:<26}{b['papers']:>6}  ({b['pct_of_family']}%)")
    p("")


def main():
    ap = argparse.ArgumentParser(description="Standing corpus/label health dashboard (read-only).")
    ap.add_argument("--json", metavar="PATH", help="also write the full report as JSON to PATH")
    args = ap.parse_args()

    papers, pass2, pass3 = load()
    report = compute(papers, pass2, pass3)
    render(report)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
