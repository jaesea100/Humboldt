"""
injection_test.py — Live-injection GATE (PLAN_representation_diagnostics_and_judge_flywheel §2, Task 1)

WHAT THIS DECIDES
  Disambiguates the 0/N cross-domain failure between three causes:
    (a) representation cannot place true structural analogs near each other,
    (b) representation has signal but ranking/reranking buries it,
    (c) the corpus simply lacks real analogs for the query set.
  It removes (c) by CONSTRUCTION: for each real corpus paper we synthesize a "twin" — an
  LLM rewrite that transplants the abstract into a DIFFERENT domain's vocabulary while
  preserving the exact causal structure (same steps, same amplification/threshold/feedback
  pattern, no distinctive source-domain nouns). A true structural analog is therefore
  GUARANTEED to exist and be phrased clearly. We then query the LIVE retrieval system with
  the original paper's mechanism description and ask: where does the twin rank?

HOW IT STAYS FAITHFUL
  The twin is scored INSIDE the live /query path (inject_candidates hook, server.py §Task 1),
  so it competes under the exact same qnorm(family, blend) + fusion weights as the real pool.
  Nothing is persisted: the twin never enters the papers table, enrichment, or the results
  array. The twin's P2/P3 vectors come from running it through the real pass_1 -> pass_2 ->
  pass_3 pipeline in-memory (same canonical_sentence / canonical_sentence_p3 the live corpus
  uses), so the test measures the production representation, not a shortcut.

PRE-COMMITTED DECISION BRANCHES (per plan §2 — do NOT soften after seeing results)
  twin in top-10 for >=70% of pairs      -> representation OK; bottleneck is elsewhere -> Task 2.
  twin outside top-10 but inside top-100 -> weak-but-real signal; ranking is the bottleneck -> reranker.
  twin outside top-100 for most pairs    -> representation cannot place true analogs -> repr. work.
  wildly inconsistent across pairs        -> INCONCLUSIVE (not partial success); rerun with more pairs.

USAGE (server warm on :8000, auth off; DEEPSEEK_API_KEY in .env):
  venv/bin/python experiments/injection_test.py --n 18 --out experiments/injection

Version Log
  0.1  2026-07-05  Claude (Cowork)  Initial. Twin synthesis + in-memory pass1/2/3 + live-injection
                   ranking via server inject_candidates hook. Judge-free: twins are guaranteed
                   analogs, so recall = twin rank (no per-candidate judging needed).
"""

import os, sys, json, time, argparse, importlib.util
from collections import defaultdict
import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pass1, pass2, pass3   # reuse their prompts, clients, and deterministic builders

client = pass2.client        # shared DeepSeek client (same one the pipeline uses)
supabase = pass2.supabase


# ── Twin synthesis ────────────────────────────────────────────────────────────
TWIN_SYSTEM = (
    "You rewrite a scientific abstract so it describes the SAME causal mechanism in a COMPLETELY "
    "DIFFERENT scientific domain. The rewrite must preserve the exact causal structure: the same "
    "number of causal steps, the same pattern of amplification / threshold / feedback / propagation, "
    "the same direction of cause and effect. It must NOT reuse any distinctive noun from the source "
    "domain (no source-domain organisms, materials, instruments, or field-specific jargon) — a reader "
    "must not be able to guess the source field. Keep it one paragraph, plausible as a real abstract."
)
TWIN_INSTRUCTIONS = (
    "Return ONLY JSON with keys:\n"
    '  "target_domain": the new field you transplanted into (must differ from the source field)\n'
    '  "twin_abstract": the rewritten abstract (same causal structure, new domain vocabulary)\n'
)


def make_twin(source_abstract, source_domain):
    user = (f"SOURCE FIELD: {source_domain}\nSOURCE ABSTRACT:\n{source_abstract}\n\n{TWIN_INSTRUCTIONS}")
    resp = client.chat.completions.create(
        model="deepseek-chat", temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": TWIN_SYSTEM}, {"role": "user", "content": user}],
    )
    d = json.loads(resp.choices[0].message.content)
    return d.get("twin_abstract", "").strip(), d.get("target_domain", "").strip()


# ── In-memory pipeline (no DB writes) ─────────────────────────────────────────
def run_pass1_inmem(abstract):
    """Main extraction only (twins are clean text; skip the reflection retry)."""
    abstract = pass1.sanitize_abstract(abstract)
    resp = client.chat.completions.create(
        model="deepseek-chat", temperature=0.0,
        messages=[{"role": "user", "content": pass1.PROMPT.replace("{abstract}", abstract)}])
    data = json.loads(pass1.clean_json(resp.choices[0].message.content))
    results_raw = data.get("results", "")
    results_str = pass1.coerce_to_str(
        results_raw.get("finding", "") if isinstance(results_raw, dict) else results_raw).strip()
    return {
        "key_entities": pass1.coerce_to_str(data.get("key_entities", "")).strip(),
        "methods":      pass1.coerce_to_str(data.get("methods", "")).strip(),
        "results":      results_str,
        "limitations":  (data.get("limitations") or "none stated").strip() or "none stated",
        "context":      pass1.coerce_to_str(data.get("context", "")).strip(),
    }


def run_pass2_inmem(p1_row):
    """Replicates pass2.process_paper minus the DB insert; returns the pass_2 record dict."""
    remapped = pass2.remap_pass1(p1_row)
    raw = pass2.run_main_pass(remapped)
    try:
        data = json.loads(pass2.clean_json(raw))
        if not pass2.is_valid(data):
            raise ValueError("ontology validation failed")
    except Exception:
        time.sleep(1)
        data = json.loads(pass2.clean_json(pass2.run_consistency_check(raw)))
    constraints = data.get("constraints", [])
    if isinstance(constraints, str):
        constraints = [constraints]
    constraints = constraints[:2]
    return {
        "system_type": data.get("system_type", ""),
        "mechanism_types": sorted(data.get("mechanism_types", [])),
        "effect_type": data.get("effect_type", ""),
        "constraints": constraints,
        "causal_summary": data.get("causal_summary", ""),
        "canonical_sentence": pass2.build_canonical_sentence(data, constraints),
        "reasoning_mechanisms": data.get("reasoning_mechanisms", ""),
        "reasoning_constraints": data.get("reasoning_constraints", ""),
    }


def run_pass3_inmem(p2_row, domain):
    """pass3.process_paper is already side-effect-free; feed it a synthetic row."""
    row = {"paper_id": "__twin__", "domain": domain,
           "causal_summary": p2_row["causal_summary"],
           "canonical_sentence": p2_row["canonical_sentence"],
           "reasoning_mechanisms": p2_row["reasoning_mechanisms"],
           "reasoning_constraints": p2_row["reasoning_constraints"]}
    return pass3.process_paper(row)


# ── Corpus sampling: a spread across mechanism families and domains ───────────
def _fetch_all(table, select):
    rows, off = [], 0
    while True:
        b = supabase.table(table).select(select).range(off, off + 999).execute().data
        rows.extend(b)
        if len(b) < 1000:
            break
        off += 1000
    return rows


def select_sample(n):
    p3 = {r["paper_id"]: r for r in _fetch_all("pass_3", "paper_id, mechanism_family")}
    p2 = {r["paper_id"]: r for r in _fetch_all("pass_2", "paper_id, causal_summary, canonical_sentence")}
    papers = {r["paper_id"]: r for r in _fetch_all("papers", "paper_id, title, abstract, domain")}
    # bucket by family -> list of eligible pids (spread across domains within a family);
    # then round-robin ACROSS families so the sample covers as many mechanism families
    # (and, via the domain spread inside each, as many domains) as possible.
    fam_buckets = defaultdict(lambda: defaultdict(list))
    for pid, pr in papers.items():
        if pid in p3 and pid in p2 and (pr.get("abstract") or "").strip() and (p2[pid].get("causal_summary") or "").strip():
            fam_buckets[p3[pid]["mechanism_family"]][pr["domain"]].append(pid)
    # within each family, interleave its domains so we don't pull two same-domain papers first
    fam_queues = {}
    for fam, doms in fam_buckets.items():
        dom_lists = [sorted(v) for v in doms.values()]
        interleaved, di = [], 0
        while any(dom_lists):
            lst = dom_lists[di % len(dom_lists)]
            if lst:
                interleaved.append(lst.pop(0))
            else:
                dom_lists.pop(di % len(dom_lists)); continue
            di += 1
        fam_queues[fam] = interleaved
    fams = sorted(fam_queues)
    picked, fi = [], 0
    while len(picked) < n and any(fam_queues.values()):
        fam = fams[fi % len(fams)]
        q = fam_queues[fam]
        if q:
            pid = q.pop(0)
            picked.append({"paper_id": pid, "domain": papers[pid]["domain"],
                           "title": papers[pid].get("title", ""), "abstract": papers[pid]["abstract"],
                           "family": p3[pid]["mechanism_family"], "mech_desc": p2[pid]["causal_summary"]})
        fi += 1
    return picked


# ── Live injection ────────────────────────────────────────────────────────────
def inject_rank(server, mech_desc, twin_id, canonical, canonical_p3):
    r = httpx.post(f"{server}/query", timeout=120.0, json={
        "query": mech_desc, "top_k": 50, "explain": False,
        "inject_candidates": [{"id": twin_id, "canonical_sentence": canonical,
                               "canonical_sentence_p3": canonical_p3}]})
    r.raise_for_status()
    ranks = (r.json() or {}).get("injected_ranks") or []
    return ranks[0] if ranks else None


def main():
    ap = argparse.ArgumentParser(description="Live-injection gate (Task 1).")
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--out", default="experiments/injection")
    ap.add_argument("--top10", type=int, default=10, help="primary threshold (Jackson's call)")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set"); sys.exit(1)
    if httpx.get(f"{args.server}/health", timeout=10).status_code != 200:
        print("error: server not healthy"); sys.exit(1)

    sample = select_sample(args.n)
    print(f"selected {len(sample)} papers across {len({s['family'] for s in sample})} families / "
          f"{len({s['domain'] for s in sample})} domains\n")

    rows = []
    for s in sample:
        try:
            twin_abs, tgt = make_twin(s["abstract"], s["domain"])
            if not twin_abs:
                print(f"  ✗ {s['paper_id']}: empty twin"); continue
            p1 = run_pass1_inmem(twin_abs)
            p2 = run_pass2_inmem(p1)
            p3 = run_pass3_inmem(p2, tgt)
            if not p3:
                print(f"  ✗ {s['paper_id']}: pass3 failed on twin"); continue
            res = inject_rank(args.server, s["mech_desc"], s["paper_id"],
                              p2["canonical_sentence"], p3["canonical_sentence_p3"])
            if not res:
                print(f"  ✗ {s['paper_id']}: no injected_rank returned"); continue
            rank, pool = res["rank_among_real"], res["real_pool_size"]
            rows.append({"paper_id": s["paper_id"], "source_domain": s["domain"], "target_domain": tgt,
                         "family": s["family"], "src_family": s["family"], "twin_family": p3["mechanism_family"],
                         "rank": rank, "pool_size": pool, "score_p2": res["score_p2"], "score_p3": res["score_p3"],
                         "fused": res["fused"]})
            print(f"  {s['family']:26} {s['domain']:16}->{tgt:16} rank={rank}/{pool} "
                  f"(p2={res['score_p2']} p3={res['score_p3']}) twinfam={p3['mechanism_family']}")
        except Exception as e:
            print(f"  ✗ {s['paper_id']}: {e}")

    if not rows:
        print("no pairs completed"); sys.exit(1)

    n = len(rows)
    top10 = sum(1 for r in rows if r["rank"] <= args.top10)
    top100 = sum(1 for r in rows if r["rank"] <= 100)
    miss = sum(1 for r in rows if r["rank"] > 100)
    ranks = sorted(r["rank"] for r in rows)
    med = ranks[len(ranks) // 2]
    print(f"\n=== INJECTION GATE ({n} pairs) ===")
    print(f"  twin in top-{args.top10}: {top10}/{n} ({top10/n:.0%})")
    print(f"  twin in top-100:  {top100}/{n} ({top100/n:.0%})")
    print(f"  twin beyond 100:  {miss}/{n} ({miss/n:.0%})")
    print(f"  rank distribution: min={ranks[0]} median={med} max={ranks[-1]}")

    if top10 / n >= 0.70:
        branch = ("A: representation has sufficient signal (>=70% top-10). Bottleneck is elsewhere "
                  "(rerank / corpus density for REAL analogs / filtering). Proceed to Task 2; treat "
                  "multi-vector/rerank as the next lever, NOT representation redesign.")
    elif (top100 - top10) / n >= 0.5 and top100 / n >= 0.7:
        branch = ("B: weak-but-real signal (twins mostly land 11..100, not top-10). Ranking/reranking "
                  "is the bottleneck, not representation. Prioritize a reranker over a representation rewrite.")
    elif miss / n > 0.5:
        branch = ("C: representation CANNOT place guaranteed analogs near the query (>50% beyond top-100). "
                  "This justifies representation-level work (multi-vector first; not full contrastive retrain "
                  "without Task 3 data).")
    else:
        branch = ("INCONCLUSIVE (no branch cleanly fires — spread across regimes). Per plan §2, treat as "
                  "inconclusive NOT partial success; rerun with a larger pair set before acting.")
    print(f"\n  -> BRANCH {branch}")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"n": n, "top10": top10, "top100": top100, "miss": miss,
                   "primary_threshold": args.top10, "branch": branch, "rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()
