"""
recall_probe.py — is the bottleneck now RECALL (corpus/MAC), and which kind?

WHY
  The judge-gate (precision) is validated. Open question: does the pipeline ever surface a TRUE-POSITIVE
  GOOD lead, or does MAC only ever hand the judge same-topic neighbors? This batches the MAC->judge pipeline
  over the real outreach cohort (final10 questions) and reports the two numbers that decide the fork:
    - GOOD-lead hit rate (how often >=1 candidate clears the judge)
    - MAC domain skew (does retrieval pull the corpus's dominant field regardless of the query's field?)

DECISION RULE (Gemini's fork)
  - Scenario A: decent GOOD hit rate / diverse MAC domains -> pipeline works, just tune; corpus breadth lifts it.
  - Scenario B: ~0 GOOD AND MAC domains skew to one field regardless of query -> MAC has topical gravity;
    fix the MAC stage (neutral_view embedding / domain-noun stripping / alt embedding) before expanding corpus.

USAGE (server warm + DEEPSEEK_API_KEY; PUZZLE_DEEPSEEK_MODEL optional):
  PUZZLE_DEEPSEEK_MODEL=deepseek-v4-flash venv/bin/python experiments/recall_probe.py --final10 final10.json --top-k 15 --judge-k 6 --out experiments/recall

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. Batches MAC(/query)->judge over final10 queries; reports GOOD
                   hit rate, per-query MAC domain mix, and overall domain skew. Reuses the validated judge.
  0.2  2026-07-05  Claude (Cowork)  Task 2 of PLAN_representation_diagnostics_and_judge_flywheel: pass
                   paper_id / MAC score / rank through to the judge (feeds the new verdict flywheel log),
                   and record per-query rank of the first GOOD lead (recall@K needs rank, not just hit).
"""

import os, json, argparse, sys, importlib.util
from collections import Counter
try:
    import httpx as _http
    def _post(url, p): return _http.post(url, json=p, timeout=90.0).json()
    def _get(url): return _http.get(url, timeout=10.0)
except Exception:
    import requests as _http
    def _post(url, p): return _http.post(url, json=p, timeout=90.0).json()
    def _get(url): return _http.get(url, timeout=10.0)

_spec = importlib.util.spec_from_file_location(
    "match_fidelity_judge", os.path.join(os.path.dirname(__file__), "match_fidelity_judge.py"))
_judge = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_judge)


def main():
    ap = argparse.ArgumentParser(description="Recall probe: GOOD-lead hit rate + MAC domain skew over final10.")
    ap.add_argument("--final10", default="final10.json")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--judge-k", type=int, default=6)
    ap.add_argument("--out", default="experiments/recall")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set"); sys.exit(1)
    try:
        if _get(f"{args.server}/health").status_code != 200:
            print("error: server not healthy (run_vetter.sh)"); sys.exit(1)
    except Exception as e:
        print(f"error: cannot reach server ({e})"); sys.exit(1)

    cohort = [{"name": p["name"], "query": p.get("query", ""),
               "field": (p.get("own_domains") or [""])[0]} for p in json.load(open(args.final10)) if p.get("query")]

    rows, all_domains = [], Counter()
    for c in cohort:
      try:
        data = _post(f"{args.server}/query", {"query": c["query"], "top_k": args.top_k, "explain": False})
        results = data.get("results", []) if isinstance(data, dict) else []
        doms = Counter((r.get("domain") or "?") for r in results)
        all_domains.update(doms)
        verdicts = []
        for rank, r in enumerate(results[:args.judge_k], start=1):
            rec = {"field": c["field"], "question": c["query"], "match_title": r.get("title", ""),
                   "match_domain": r.get("domain", ""), "abstract": (r.get("abstract", "") or "")[:2500],
                   "engine_shared_structure": "",
                   "paper_id": r.get("paper_id"), "mac_similarity": r.get("score"), "mac_rank": rank,
                   "caller": "recall_probe"}
            j = _judge.judge_one(rec)
            verdicts.append({"rank": rank, "paper_id": r.get("paper_id"), "mac_score": r.get("score"),
                             "domain": r.get("domain"), "verdict": j.get("verdict"),
                             "same_mechanism": j.get("same_mechanism"), "title": (r.get("title") or "")[:60]})
        n_good = sum(1 for v in verdicts if v["verdict"] == "GOOD")
        good_domains = [v["domain"] for v in verdicts if v["verdict"] == "GOOD"]
        first_good_rank = next((v["rank"] for v in verdicts if v["verdict"] == "GOOD"), None)
        rows.append({"name": c["name"], "field": c["field"], "n_good": n_good,
                     "first_good_rank": first_good_rank, "n_retrieved": len(results),
                     "mac_domains": dict(doms), "good_domains": good_domains, "verdicts": verdicts})
        print(f"  {c['name']:22} field={c['field']:18} GOOD={n_good}/{args.judge_k}  "
              f"first_good_rank={first_good_rank}  MAC_domains={dict(doms.most_common(4))}")
      except Exception as e:
        rows.append({"name": c["name"], "field": c["field"], "n_good": 0, "first_good_rank": None,
                     "n_retrieved": 0, "mac_domains": {}, "good_domains": [], "verdicts": [],
                     "error": str(e)})
        print(f"  {c['name']:22} field={c['field']:18} ERROR: {e}")

    n_queries = len(rows)
    hit_rate = sum(1 for r in rows if r["n_good"] > 0)
    all_verdicts = Counter(v["verdict"] for r in rows for v in r["verdicts"])
    print(f"\n=== RECALL VERDICT ===")
    print(f"  GOOD-lead hit rate: {hit_rate}/{n_queries} queries surfaced >=1 GOOD lead")
    print(f"  judge verdict mix (all judged): {dict(all_verdicts)}")
    print(f"  MAC domain skew (all retrieved): {dict(all_domains.most_common(8))}")
    top_dom, top_n = all_domains.most_common(1)[0]
    skew = round(top_n / sum(all_domains.values()), 2)
    print(f"  -> dominant MAC domain = {top_dom} ({skew:.0%} of all retrievals)")
    if hit_rate == 0 and skew >= 0.4:
        print("  -> SCENARIO B: MAC topical gravity (one field dominates) + no GOOD -> fix MAC before corpus.")
    elif hit_rate == 0:
        print("  -> ~SCENARIO A: MAC diverse but no GOOD -> corpus likely lacks structural analogs; expand corpus.")
    else:
        print("  -> system surfaces true positives; tune thresholds + expand corpus for more.")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"hit_rate": f"{hit_rate}/{n_queries}", "verdict_mix": dict(all_verdicts),
                   "domain_skew": dict(all_domains), "rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()
