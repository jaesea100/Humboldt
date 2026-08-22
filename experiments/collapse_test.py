"""
collapse_test.py — does the v2 representation separate REAL analogies from SURFACE ones?

WHAT IT TESTS (representation + embedding validity check on labeled pairs — NOT the full pipeline)
  For each known good/bad pair (experiments/collapse_pairs.json), for BOTH sides:
    1. extract the v2 graph (neutral_view + topology/dynamics tags + activities)  [mechanic_extract.py]
    2. compare the two sides:
       - CATEGORICAL (new literature axes): topology overlap, dynamics overlap (Jaccard)
       - EMBEDDING NEW: cosine of the entity-suppressed `neutral_view`   (preview of Phase-2 vector_neutral)
       - EMBEDDING OLD: cosine of the raw domain text                    (what Puzzle does today — baseline)
  SUCCESS = GOOD pairs converge (high NEW cosine + matching tags) and the BAD pair diverges (low NEW cosine
  + mismatched tags), AND the NEW embedding separates GOOD-vs-BAD better than the OLD embedding.
  This is the cheapest proof the new categories + new vector do the job the old single embedding could not.

USAGE (needs DEEPSEEK_API_KEY; loads bge-large via sentence-transformers, ~50s first time):
  venv/bin/python experiments/collapse_test.py --pairs experiments/collapse_pairs.json --out experiments/collapse

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. Reuses mechanic_extract.extract_one/normalize_graph; embeds with
                   the same bge-large the server uses; contrasts NEW (neutral_view) vs OLD (raw text) cosine.
"""

import os, json, argparse, sys
import importlib.util

# import extract_one / normalize_graph from the sibling extractor (same dir)
_spec = importlib.util.spec_from_file_location(
    "mechanic_extract", os.path.join(os.path.dirname(__file__), "mechanic_extract.py"))
_mx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mx)

from sentence_transformers import SentenceTransformer
import numpy as np


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 4)


def jaccard(x, y):
    sx, sy = set(x or []), set(y or [])
    if not sx and not sy:
        return 1.0
    return round(len(sx & sy) / len(sx | sy), 3) if (sx | sy) else 0.0


ACT_T = 0.55   # activity-similarity threshold for "activities aligned" (tune from reported sims)

def verdict_of(r):
    """3-band composite FAC verdict. ACTIVITY (MDC 'what's happening') is primary; topology/dynamics are
    structural support. Dynamics ABSTAINS when both sides are just 'none' (a non-informative false-agree)."""
    act_aligned = (r["activity_sim"] is not None and r["activity_sim"] >= ACT_T)
    dyn_inf = not (set(r["a_dyn"] or []) <= {"none"} and set(r["b_dyn"] or []) <= {"none"})
    topo_agree, topo_dis = r["topology_jaccard"] >= 0.5, r["topology_jaccard"] == 0
    dyn_agree = dyn_inf and r["dynamics_jaccard"] >= 0.5
    dyn_dis = dyn_inf and r["dynamics_jaccard"] == 0
    agree, dis = (topo_agree + dyn_agree), (topo_dis + dyn_dis)
    if (not act_aligned) and dis >= 1:     # activities differ AND a structural axis differs -> surface trap
        return "REJECT"
    if act_aligned and agree >= 1:          # activities align AND a structural axis agrees -> real match
        return "MATCH"
    return "REVIEW"                          # mixed (e.g. activities align but structure diverges) -> human/judge


def main():
    ap = argparse.ArgumentParser(description="Cross-domain collapse test: new representation vs surface matching.")
    ap.add_argument("--pairs", default="experiments/collapse_pairs.json")
    ap.add_argument("--out", default="experiments/collapse")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (.env)"); sys.exit(1)

    print("loading bge-large…")
    model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    pairs = json.load(open(args.pairs))["pairs"]

    rows = []
    for p in pairs:
        a, b = p["a"], p["b"]
        ga = _mx.normalize_graph(_mx.extract_one("", a["text"]))
        gb = _mx.normalize_graph(_mx.extract_one("", b["text"]))
        nva, nvb = ga.get("neutral_view", ""), gb.get("neutral_view", "")
        new_cos = cosine(model.encode(nva), model.encode(nvb)) if (nva and nvb) else None
        old_cos = cosine(model.encode(a["text"]), model.encode(b["text"]))
        topo_j = jaccard(ga.get("topology_tags"), gb.get("topology_tags"))
        dyn_j = jaccard(ga.get("dynamics_tags"), gb.get("dynamics_tags"))
        a_acts = ", ".join([(rl.get("activity") or "") for rl in (ga.get("relations") or []) if rl.get("activity")])
        b_acts = ", ".join([(rl.get("activity") or "") for rl in (gb.get("relations") or []) if rl.get("activity")])
        act_sim = cosine(model.encode(a_acts), model.encode(b_acts)) if (a_acts and b_acts) else None
        r = {"id": p["id"], "label": p["label"], "new_cos": new_cos, "old_cos": old_cos,
             "topology_jaccard": topo_j, "dynamics_jaccard": dyn_j, "activity_sim": act_sim,
             "a_topo": ga.get("topology_tags"), "b_topo": gb.get("topology_tags"),
             "a_dyn": ga.get("dynamics_tags"), "b_dyn": gb.get("dynamics_tags"),
             "a_acts": a_acts, "b_acts": b_acts, "a_neutral": nva, "b_neutral": nvb}
        r["verdict"] = verdict_of(r)
        rows.append(r)
        print(f"  [{p['label']:16}] {p['id']:34} {r['verdict']:6} actSim={act_sim} topoJ={topo_j} dynJ={dyn_j} NEW={new_cos}")

    # ── separation summary: does NEW split GOOD from BAD better than OLD? ──
    good = [r for r in rows if r["label"].startswith("GOOD") and r["new_cos"] is not None]
    bad = [r for r in rows if r["label"] == "BAD" and r["new_cos"] is not None]
    def mean(xs, k): return round(sum(x[k] for x in xs) / len(xs), 4) if xs else None
    g_new, b_new = mean(good, "new_cos"), mean(bad, "new_cos")
    g_old, b_old = mean(good, "old_cos"), mean(bad, "old_cos")
    sep_new = round(g_new - b_new, 4) if (g_new is not None and b_new is not None) else None
    sep_old = round(g_old - b_old, 4) if (g_old is not None and b_old is not None) else None
    print("\n=== SEPARATION (GOOD mean − BAD mean; bigger = better) ===")
    print(f"  NEW (neutral_view): GOOD {g_new} − BAD {b_new} = {sep_new}")
    print(f"  OLD (raw text):     GOOD {g_old} − BAD {b_old} = {sep_old}")
    verdict = ("NEW separates better — representation works"
               if (sep_new is not None and sep_old is not None and sep_new > sep_old)
               else "NEW does NOT beat OLD — rethink representation")
    print(f"  -> {verdict}")

    # ── categorical separation: does the TOPOLOGY axis flag the surface traps? ──
    g_topo, b_topo = mean(good, "topology_jaccard"), mean(bad, "topology_jaccard")
    g_dyn, b_dyn = mean(good, "dynamics_jaccard"), mean(bad, "dynamics_jaccard")
    topo_sep = round(g_topo - b_topo, 4) if (g_topo is not None and b_topo is not None) else None
    dyn_sep = round(g_dyn - b_dyn, 4) if (g_dyn is not None and b_dyn is not None) else None
    print("\n=== CATEGORICAL SEPARATION (GOOD mean − BAD mean Jaccard; the FAC signal) ===")
    print(f"  topology: GOOD {g_topo} − BAD {b_topo} = {topo_sep}   (want LARGE: topology flags traps)")
    print(f"  dynamics: GOOD {g_dyn} − BAD {b_dyn} = {dyn_sep}")
    print(f"  embedding separation was {sep_new}; if topology_sep >> embedding_sep, FAC>MAC for discrimination.")

    # ── COMPOSITE VERDICT (activity axis + 3 bands) — the hardened rule ──
    goods = [r for r in rows if r["label"].startswith("GOOD")]
    bads = [r for r in rows if r["label"] == "BAD"]
    advs = [r for r in goods if r["label"] == "GOOD_ADVERSARIAL"]
    bad_reject = [r for r in bads if r["verdict"] == "REJECT"]
    good_reject = [r for r in goods if r["verdict"] == "REJECT"]          # false rejects (want 0)
    print(f"\n=== COMPOSITE VERDICT (activity primary; ACT_T={ACT_T}; bands MATCH/REVIEW/REJECT) ===")
    print(f"  traps REJECTed:        {len(bad_reject)}/{len(bads)}   (want 4/4)")
    print(f"  GOOD false-REJECTed:   {len(good_reject)}/{len(goods)}  {[r['id'] for r in good_reject]}  (want 0)")
    print(f"  borderline -> REVIEW:  {[r['id'] for r in rows if r['verdict']=='REVIEW']}")
    print(f"  adversarial verdicts:  {[(r['id'], r['verdict']) for r in advs]}")
    rule_ok = (len(bad_reject) == len(bads)) and (len(good_reject) == 0)
    print(f"  -> hardened rule {'HOLDS (all traps rejected, no good rejected; borderline routed to REVIEW)' if rule_ok else 'still leaks — retune ACT_T or weights'}")

    write_md(args.out, rows, (g_new, b_new, sep_new), (g_old, b_old, sep_old), verdict)
    with open(f"{args.out}.json", "w") as f:
        json.dump({"rows": rows, "sep_new": sep_new, "sep_old": sep_old, "verdict": verdict,
                   "topology_sep": topo_sep, "dynamics_sep": dyn_sep,
                   "composite": {"traps_rejected": len(bad_reject), "n_bad": len(bads),
                                 "good_false_rejected": [r["id"] for r in good_reject],
                                 "review": [r["id"] for r in rows if r["verdict"] == "REVIEW"],
                                 "adversarial": [(r["id"], r["verdict"]) for r in advs],
                                 "act_threshold": ACT_T, "rule_holds": rule_ok}}, f, indent=2)
    print(f"\nwrote {args.out}.json / {args.out}.md")


def write_md(out, rows, new, old, verdict):
    L = ["# Cross-domain collapse test — new representation vs surface matching", "",
         f"**Separation (GOOD−BAD, bigger is better):** NEW(neutral_view)={new[2]} vs OLD(raw)={old[2]} → **{verdict}**",
         f"(NEW: GOOD {new[0]} / BAD {new[1]}  ·  OLD: GOOD {old[0]} / BAD {old[1]})", "",
         "| pair | label | verdict | actSim | NEW cos | OLD cos | topo J | dyn J | a_topo / b_topo | a_dyn / b_dyn | a_acts / b_acts |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['label']} | **{r.get('verdict','')}** | {r.get('activity_sim')} | {r['new_cos']} | {r['old_cos']} | {r['topology_jaccard']} | "
                 f"{r['dynamics_jaccard']} | {r['a_topo']}/{r['b_topo']} | {r['a_dyn']}/{r['b_dyn']} | {r.get('a_acts','')[:40]} / {r.get('b_acts','')[:40]} |")
    L += ["", "## neutral_views (eyeball: GOOD pairs should read as the same structure)", ""]
    for r in rows:
        L += [f"### {r['id']} ({r['label']})",
              f"- A: {r['a_neutral']}", f"- B: {r['b_neutral']}", ""]
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
