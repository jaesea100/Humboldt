"""
prompt_sensitivity.py — Is a Puzzle miss a PROMPT problem or a RETRIEVAL/ONTOLOGY ceiling?

(2026-08-22: anonymised for the public repository — the two anchor cases were
named researchers who replied privately to outreach, now "Expert A"/"Expert B".)

WHY THIS EXISTS
  Two flagship contacts (Expert A, Expert B) gave "interesting but missed" replies.
  Hypothesis under test: "we're using a bad prompt." This script isolates the ONE
  variable we can control cheaply — query phrasing — and measures whether results swing
  with wording (=> prompt-sensitive, the prompt is the lever) or stay stuck no matter the
  wording (=> retrieval/ontology/corpus ceiling, prompt-tuning won't help).

METHOD
  For each anchor case (prompt_sensitivity_cases.json) we run several MECHANISM-PRESERVING
  paraphrases, deliberately split into contrasting 'framings' (e.g. Expert A 'flow' vs
  'force'). For every run we record the SAME signals the live vetter uses
  (see vet_professor.py): best cross-domain match, its score, the cliff (drop beneath it),
  flat-top (<FLAT_EPS), family-homogeneity of the top-5, cross-domain yield, and the
  STRONG/WEAK/NONE pre-screen. Then we aggregate best-of-N vs worst-of-N per case and
  assign a verdict, and we evaluate explicit CLAIM ASSERTIONS so every statement we've
  made can be checked against numbers.

DETERMINISM
  Paraphrases are hand-written in the JSON (no LLM at runtime), so the test is reproducible.
  Re-running should reproduce the same verdicts modulo any engine score drift.

USAGE (server must be warm — e.g. after run_vetter.sh):
  venv/bin/python experiments/prompt_sensitivity.py --server http://localhost:8000 \
      --cases experiments/prompt_sensitivity_cases.json --out experiments/psens

OUTPUTS
  <out>_runs.csv      one row per paraphrase run (all raw metrics)
  <out>_summary.md    per-case verdict + per-framing aggregates + the CLAIMS table
  <out>.json          everything, machine-readable

Version Log
  1.0  2026-06-28  Claude (Cowork)  Initial. Reuses vet_professor.py definitions (FLAT_EPS=0.02,
                   cliff = drop from best cross-domain hit to the next result beneath it,
                   prescreen STRONG/WEAK/NONE). Adds family-homogeneity flag + claim assertions.
  1.1  2026-06-28  Claude (Cowork)  BUGFIX: /query now sent with explain=True (matches vet_professor.py).
                   v1.0 omitted it, so shared_structure was empty, every run capped at WEAK, and every
                   case mis-reported as RETRIEVAL-CEILING (the positive control correctly exposed this).
                   The phrasing-variance findings from v1.0 (scores/cliffs) were unaffected and stand;
                   only the STRONG/WEAK verdict column was invalid and is fixed here.
"""

import argparse, csv, json, statistics, sys
from collections import Counter

try:
    import httpx as _http
    def _post(url, payload): return _http.post(url, json=payload, timeout=90.0).json()
    def _get(url): return _http.get(url, timeout=10.0)
except Exception:                                    # pragma: no cover
    import requests as _http
    def _post(url, payload): return _http.post(url, json=payload, timeout=90.0).json()
    def _get(url): return _http.get(url, timeout=10.0)

FLAT_EPS = 0.02            # same tolerance as vet_professor.py / PUZZLE_CLIFF_GATE
STRUCT_MIN_LEN = 40        # a real shared-structure statement is a sentence (vet_professor.py)


# ── metric helpers (mirrors vet_professor.py so numbers match the live vetter) ──────────

def _shared(best):
    conn = (best or {}).get("connection", {}) or {}
    return (conn.get("shared_structure") or conn.get("hypothesis") or conn.get("direction") or "")


def metrics_for_run(results, own_domains, target_family, flat_eps, homog_flag_thresh):
    """Compute the per-run signal block from raw engine results."""
    own = {d.lower() for d in own_domains}
    top5 = results[:5]
    fams5 = [(r.get("mechanism_family") or "").lower() for r in top5]
    doms5 = [(r.get("domain") or "").lower() for r in top5]

    cross = [r for r in top5 if (r.get("domain") or "").lower() not in own]
    cross_domains = sorted({(r.get("domain") or "").lower() for r in cross})
    best = cross[0] if cross else None

    # cliff = drop from the best cross-domain hit to the next result beneath it (full pool)
    cliff = None
    if best is not None:
        try:
            i = results.index(best)
            if best.get("score") is not None and i + 1 < len(results) and results[i + 1].get("score") is not None:
                cliff = round(best["score"] - results[i + 1]["score"], 4)
        except ValueError:
            cliff = None
    flat_top = (cliff is not None and cliff < flat_eps)

    # family homogeneity of the top-5 + proposed flag
    fam_counts = Counter([f for f in fams5 if f])
    dominant_family, dom_count = (fam_counts.most_common(1)[0] if fam_counts else ("", 0))
    homogeneity = round(dom_count / max(1, len(fams5)), 3)
    top1_family = (results[0].get("mechanism_family") or "").lower() if results else ""
    homogeneity_flag = (homogeneity >= homog_flag_thresh and dominant_family == top1_family and top1_family != "")

    shared = _shared(best)
    n_cross = len(cross_domains)
    if n_cross >= 2 and best and len(shared) >= STRUCT_MIN_LEN and not flat_top:
        prescreen = "STRONG-CANDIDATE"
    elif n_cross >= 1 and best:
        prescreen = "WEAK-CANDIDATE"
    else:
        prescreen = "NONE"

    tf = (target_family or "").lower() or None
    family_hit_top1 = (top1_family == tf) if tf else None
    family_hit_any5 = (tf in fams5) if tf else None

    return {
        "prescreen": prescreen,
        "best_score": (best or {}).get("score"),
        "cliff": cliff,
        "flat_top": flat_top,
        "homogeneity": homogeneity,
        "dominant_family": dominant_family,
        "homogeneity_flag": homogeneity_flag,
        "top1_family": top1_family,
        "n_cross_domains": n_cross,
        "cross_domains": cross_domains,
        "family_hit_top1": family_hit_top1,
        "family_hit_any5": family_hit_any5,
        "best_title": (best or {}).get("title", "")[:80],
        "best_domain": (best or {}).get("domain", ""),
        "top5_families": fams5,
        "top5_domains": doms5,
    }


def run_success(m, target_family, strong_floor):
    """A run 'succeeds' = a confident, non-flat, on-target cross-domain twin."""
    if m["best_score"] is None or m["flat_top"]:
        return False
    if m["best_score"] < strong_floor:
        return False
    if m["prescreen"] != "STRONG-CANDIDATE":
        return False
    if target_family and m["family_hit_top1"] is False:
        return False
    return True


# ── driver ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Prompt-sensitivity vs retrieval-ceiling probe for Puzzle.")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--cases", default="experiments/prompt_sensitivity_cases.json")
    ap.add_argument("--out", default="experiments/psens")
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    cfg = json.load(open(args.cases))
    th = cfg.get("_thresholds", {})
    flat_eps = th.get("flat_eps", FLAT_EPS)
    homog_thresh = th.get("homogeneity_flag", 0.8)
    strong_floor = th.get("strong_score_floor", 0.6)
    flatten_gap = th.get("flatten_gap", 0.2)

    # health check so a cold server fails loudly instead of silently returning []
    try:
        if _get(f"{args.server}/health").status_code != 200:
            print(f"error: server at {args.server} not healthy. Start it (e.g. run_vetter.sh) first.")
            sys.exit(1)
    except Exception as e:
        print(f"error: cannot reach {args.server} ({e}). Start the server first.")
        sys.exit(1)

    runs = []          # flat list of every paraphrase run
    by_case = {}       # case_id -> list of run metric dicts

    for case in cfg["cases"]:
        cid, name = case["id"], case["name"]
        own, target = case.get("own_domains", []), case.get("target_family")
        by_case[cid] = []
        for ph in case["phrasings"]:
            # explain=True is REQUIRED: it triggers the server's connection/shared_structure
            # layer that the STRONG pre-screen depends on (vet_professor.py sends the same).
            # Without it shared_structure is empty -> every run caps at WEAK -> false CEILING.
            data = _post(f"{args.server}/query", {"query": ph["query"], "top_k": args.top_k, "explain": True})
            results = data.get("results", []) if isinstance(data, dict) else []
            m = metrics_for_run(results, own, target, flat_eps, homog_thresh)
            m.update({"case": cid, "name": name, "label": ph["label"],
                      "framing": ph.get("framing", ""), "query": ph["query"],
                      "success": run_success(m, target, strong_floor)})
            runs.append(m)
            by_case[cid].append(m)
            print(f"  [{cid:24}] {ph['label']:10} {m['prescreen']:16} "
                  f"score={m['best_score']} cliff={m['cliff']} homog={m['homogeneity']} "
                  f"flag={'Y' if m['homogeneity_flag'] else '-'} hit={m['family_hit_top1']}")

    # per-case verdict
    verdicts = {}
    for cid, ms in by_case.items():
        succ = [m["success"] for m in ms]
        if all(succ):
            v = "ROBUST"
        elif any(succ):
            v = "PROMPT-SENSITIVE"
        else:
            v = "RETRIEVAL-CEILING"
        scores = [m["best_score"] for m in ms if m["best_score"] is not None]
        verdicts[cid] = {
            "verdict": v,
            "n_runs": len(ms), "n_success": sum(succ),
            "score_min": min(scores) if scores else None,
            "score_max": max(scores) if scores else None,
            "score_std": round(statistics.pstdev(scores), 4) if len(scores) > 1 else 0.0,
        }

    claims = evaluate_claims(by_case, strong_floor, flatten_gap, homog_thresh)
    write_outputs(args.out, runs, verdicts, claims, cfg)

    print("\n=== VERDICTS ===")
    for cid, v in verdicts.items():
        print(f"  {cid:24} {v['verdict']:18} ({v['n_success']}/{v['n_runs']} runs succeed, "
              f"score {v['score_min']}–{v['score_max']}, std {v['score_std']})")
    print("\n=== CLAIMS ===")
    for c in claims:
        print(f"  [{ 'PASS' if c['pass'] else 'FAIL' }] {c['id']}: {c['detail']}")
    print(f"\nwrote {args.out}_runs.csv / {args.out}_summary.md / {args.out}.json")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def evaluate_claims(by_case, strong_floor, flatten_gap, homog_thresh):
    """Each claim is an explicit, falsifiable check tied to specific cases. PASS/FAIL + numbers."""
    out = []

    def grp(cid, framing):
        return [m for m in by_case.get(cid, []) if m["framing"] == framing]

    # 1. Expert A 'flow' framing is a single-family topic basin
    gflow = grp("goldman", "flow")
    flow_homog = _mean([m["homogeneity"] for m in gflow])
    out.append({"id": "GOLDMAN_BASIN",
                "pass": (flow_homog is not None and flow_homog >= homog_thresh),
                "detail": f"goldman 'flow' mean top-5 homogeneity = {flow_homog} (flag if >= {homog_thresh})"})

    # 2. Does a 'force' reframe escape the basin? prompt-sensitive vs ceiling for Expert A
    gforce = grp("goldman", "force")
    force_homog = _mean([m["homogeneity"] for m in gforce])
    flow_dom = Counter([m["dominant_family"] for m in gflow]).most_common(1)[0][0] if gflow else ""
    force_dom = Counter([m["dominant_family"] for m in gforce]).most_common(1)[0][0] if gforce else ""
    escaped = (force_homog is not None and force_homog < homog_thresh) or (force_dom != flow_dom)
    out.append({"id": "GOLDMAN_PROMPT_LEVER",
                "pass": escaped,
                "detail": f"force-framing homogeneity {force_homog} dom='{force_dom}' vs flow dom='{flow_dom}' "
                          f"-> {'PROMPT-SENSITIVE (reframe escapes basin)' if escaped else 'CEILING (basin persists)'}"})

    # 3. Threshold framing inflated confidence vs the faithful proofreading framing
    thr = by_case.get("chakraborty_threshold", [])
    pr = by_case.get("chakraborty_proofreading", [])
    thr_mean = _mean([m["best_score"] for m in thr])
    pr_mean = _mean([m["best_score"] for m in pr])
    gap = round((thr_mean - pr_mean), 4) if (thr_mean is not None and pr_mean is not None) else None
    out.append({"id": "CHAK_FLATTEN",
                "pass": (gap is not None and gap >= flatten_gap),
                "detail": f"mean best_score threshold {thr_mean} − proofreading {pr_mean} = {gap} (flatten if >= {flatten_gap})"})

    # 4. Proofreading mechanism is unreachable regardless of phrasing => ceiling, not prompt
    pr_scores = [m["best_score"] for m in pr if m["best_score"] is not None]
    pr_max = max(pr_scores) if pr_scores else None
    pr_any_strong = any(m["prescreen"] == "STRONG-CANDIDATE" for m in pr)
    out.append({"id": "CHAK_PROOFREADING_CEILING",
                "pass": (pr_max is not None and pr_max < strong_floor and not pr_any_strong),
                "detail": f"proofreading max best_score = {pr_max} (< {strong_floor}?), any STRONG = {pr_any_strong} "
                          f"-> {'CEILING' if (pr_max is not None and pr_max < strong_floor and not pr_any_strong) else 'reachable'}"})

    # 5. Positive control is robust (sanity: the harness can detect success)
    tc = by_case.get("trophic_cascade_control", [])
    tc_hits = [m["family_hit_top1"] for m in tc]
    out.append({"id": "CONTROL_ROBUST",
                "pass": (len(tc_hits) > 0 and all(h is True for h in tc_hits)),
                "detail": f"trophic control family_hit_top1 across runs = {tc_hits} (all True expected)"})

    # 6. Homogeneity flag is specific: fires on Expert A-flow, not on healthy Expert C
    pa = by_case.get("paulsson_control", [])
    gflow_flag = any(m["homogeneity_flag"] for m in gflow)
    pa_flag = any(m["homogeneity_flag"] for m in pa)
    out.append({"id": "FLAG_SPECIFICITY",
                "pass": (gflow_flag and not pa_flag),
                "detail": f"flag fires on goldman-flow={gflow_flag}, on paulsson={pa_flag} (want True / False)"})

    return out


def write_outputs(out, runs, verdicts, claims, cfg):
    cols = ["case", "name", "label", "framing", "prescreen", "best_score", "cliff", "flat_top",
            "homogeneity", "dominant_family", "homogeneity_flag", "top1_family",
            "n_cross_domains", "family_hit_top1", "family_hit_any5", "success",
            "best_domain", "best_title", "query"]
    with open(f"{out}_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow(r)

    with open(f"{out}.json", "w") as f:
        json.dump({"verdicts": verdicts, "claims": claims, "runs": runs}, f, indent=2)

    lines = ["# Prompt-sensitivity vs retrieval-ceiling — results", "",
             "> Decision rule per case: ALL paraphrases succeed = ROBUST; SOME = PROMPT-SENSITIVE "
             "(wording is the lever); NONE = RETRIEVAL-CEILING (prompt won't fix it).", "",
             "## Verdicts", "", "| Case | Verdict | runs ok | score min–max | score std |",
             "|---|---|---|---|---|"]
    for cid, v in verdicts.items():
        lines.append(f"| {cid} | **{v['verdict']}** | {v['n_success']}/{v['n_runs']} | "
                     f"{v['score_min']}–{v['score_max']} | {v['score_std']} |")
    lines += ["", "## Claims verification", "", "| Claim | Result | Detail |", "|---|---|---|"]
    for c in claims:
        lines.append(f"| {c['id']} | {'✅ PASS' if c['pass'] else '❌ FAIL'} | {c['detail']} |")
    lines += ["", "## Per-run detail", "", "| case | label | framing | prescreen | score | cliff | homog | flag | hit | top1_family |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['case']} | {r['label']} | {r['framing']} | {r['prescreen']} | "
                     f"{r['best_score']} | {r['cliff']} | {r['homogeneity']} | "
                     f"{'Y' if r['homogeneity_flag'] else '-'} | {r['family_hit_top1']} | {r['top1_family']} |")
    with open(f"{out}_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
