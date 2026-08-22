"""
kconsensus_test.py — does STABILIZING the categorical signal (K-consensus soft distributions) recover
its strong separation WITHOUT the run-to-run flips — and does it actually stop traps leaking?

WHY (resolves the instability vs the discriminating signal)
  Across our tests: text-embeddings are stable but weak (~0.12 separation); categorical tags (dynamics)
  are strong (~0.5) but flip run-to-run. Fix: extract K times at temp>0 and aggregate each axis into a
  SOFT DISTRIBUTION (vote fractions), turning boundary coin-flips into a stable continuous coordinate that
  also preserves multi-membership. Then score pairs by soft-profile similarity.

CAVEAT WE ARE EXPLICITLY TESTING (per ChatGPT): K-consensus fixes VARIANCE, not BIAS. It will smooth the
  flips, but it will NOT remove systematic misclassification / semantic leakage (e.g. "increase" -> a
  threshold inference). So the decisive metric is NOT separation alone — it is whether the TRAPS stop
  leaking (every BAD below every GOOD). If traps still leak after stabilizing, that's the signal we need
  graph-derived structural features next.

USAGE (needs DEEPSEEK_API_KEY; loads bge-large is NOT needed — this is categorical only):
  venv/bin/python experiments/kconsensus_test.py --pairs experiments/collapse_pairs.json --k 5 --out experiments/kcons
  Run it TWICE (different --out) to check cross-execution stability; I'll diff the two soft profiles.

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. K extractions at temp 0.7 -> soft topology+dynamics vectors;
                   cosine + Jensen-Shannon similarity; reports separation, CLEAN trap separation (the real
                   metric), and within-run profile entropy. No embeddings (categorical only).
"""

import os, json, argparse, sys, importlib.util, math
from collections import Counter

_spec = importlib.util.spec_from_file_location(
    "mechanic_extract", os.path.join(os.path.dirname(__file__), "mechanic_extract.py"))
_mx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mx)

TOPOS = ["mechanism", "pathway", "cascade", "network"]
DYNS = ["threshold", "positive_feedback", "negative_feedback", "oscillation", "phase_transition", "none"]


def soft_profile(graphs, vocab):
    """Vote fraction per category across K extractions -> normalized distribution over `vocab`."""
    c = Counter()
    for g in graphs:
        tags = set((g.get("topology_tags") if vocab is TOPOS else g.get("dynamics_tags")) or [])
        for t in tags:
            if t in vocab:
                c[t] += 1
    vec = [c.get(v, 0) for v in vocab]
    s = sum(vec)
    return [x / s for x in vec] if s else [0.0] * len(vocab)


def cosine(a, b):
    da = math.sqrt(sum(x * x for x in a)); db = math.sqrt(sum(x * x for x in b))
    return round(sum(x * y for x, y in zip(a, b)) / (da * db), 4) if da and db else 0.0


def jsd(p, q):
    """Jensen-Shannon similarity = 1 - JS divergence (base 2). 1 = identical distributions."""
    m = [(x + y) / 2 for x, y in zip(p, q)]
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0 and y > 0)
    div = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return round(1 - div, 4)


def entropy(p):
    return round(-sum(x * math.log2(x) for x in p if x > 0), 3)


def main():
    ap = argparse.ArgumentParser(description="K-consensus soft-categorical test (variance fix for the strong signal).")
    ap.add_argument("--pairs", default="experiments/collapse_pairs.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--out", default="experiments/kcons")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (.env)"); sys.exit(1)

    pairs = json.load(open(args.pairs))["pairs"]
    rows = []
    for p in pairs:
        ga = [_mx.normalize_graph(_mx.extract_one("", p["a"]["text"], temperature=args.temp)) for _ in range(args.k)]
        gb = [_mx.normalize_graph(_mx.extract_one("", p["b"]["text"], temperature=args.temp)) for _ in range(args.k)]
        a_topo, b_topo = soft_profile(ga, TOPOS), soft_profile(gb, TOPOS)
        a_dyn, b_dyn = soft_profile(ga, DYNS), soft_profile(gb, DYNS)
        topo_sim, dyn_sim = cosine(a_topo, b_topo), cosine(a_dyn, b_dyn)
        topo_jsd, dyn_jsd = jsd(a_topo, b_topo), jsd(a_dyn, b_dyn)
        # WEAKEST-AXIS (min), not mean: each trap is killed by ONE axis but false-agrees on the other,
        # so mean dilutes the catch. min = the soft version of "complete mismatch on either axis = trap".
        combined = round(min(topo_sim, dyn_sim), 4)
        rows.append({"id": p["id"], "label": p["label"], "topo_sim": topo_sim, "dyn_sim": dyn_sim,
                     "topo_jsd": topo_jsd, "dyn_jsd": dyn_jsd, "combined": combined,
                     "a_topo": a_topo, "b_topo": b_topo, "a_dyn": a_dyn, "b_dyn": b_dyn,
                     "a_topo_H": entropy(a_topo), "a_dyn_H": entropy(a_dyn)})
        print(f"  [{p['label']:16}] {p['id']:34} combined={combined} topo_sim={topo_sim} dyn_sim={dyn_sim} "
              f"(JSD topo={topo_jsd} dyn={dyn_jsd})")

    good = [r for r in rows if r["label"].startswith("GOOD")]
    bad = [r for r in rows if r["label"].startswith("BAD")]          # includes BAD_HARD
    hard = [r for r in rows if r["label"] == "BAD_HARD"]
    def m(xs, k): return round(sum(x[k] for x in xs) / len(xs), 4) if xs else None
    for metric in ("combined", "dyn_sim", "topo_sim"):
        sep = round(m(good, metric) - m(bad, metric), 4)
        bmax = max(r[metric] for r in bad); gmin = min(r[metric] for r in good)
        clean = bmax < gmin
        leaks = [r["id"] for r in bad if r[metric] >= gmin]
        print(f"\n=== {metric}: GOOD {m(good,metric)} − BAD {m(bad,metric)} = {sep} ===")
        print(f"  CLEAN trap separation? {clean}  (BAD max {bmax} vs GOOD min {gmin})")
        if leaks:
            print(f"  TRAPS LEAKING (>= good min): {leaks}")

    # ── BAD_HARD stress: do both-axes traps leak through MIN? (the known higher-order failure case) ──
    print(f"\n=== BAD_HARD stress (combined=MIN) — the both-axes test ===")
    for r in hard:
        print(f"  {r['id']:34} combined={r['combined']}  topo_sim={r['topo_sim']} dyn_sim={r['dyn_sim']}")
    gmin = min(r["combined"] for r in good)
    hard_leaks = [r["id"] for r in hard if r["combined"] >= gmin]
    print(f"  -> BAD_HARD leaking past GOOD-min ({gmin}): {hard_leaks or 'none'}  "
          f"{'(MIN catches them — more robust than feared)' if not hard_leaks else '(MIN misses higher-order mismatch -> graph features needed)'}")

    # ── BANDS (don't lock a point threshold): reject <0.3 / review / accept >0.6 ──
    REJ, ACC = 0.3, 0.6
    def band(v): return "REJECT" if v < REJ else ("ACCEPT" if v > ACC else "REVIEW")
    print(f"\n=== BANDS on combined=MIN (reject<{REJ} / review / accept>{ACC}) ===")
    for r in sorted(rows, key=lambda x: x["combined"]):
        print(f"  {band(r['combined']):6} {r['combined']:5}  [{r['label']:16}] {r['id']}")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"k": args.k, "temp": args.temp, "rows": rows}, f, indent=2)
    L = ["# K-consensus soft-categorical test", "",
         f"K={args.k}, temp={args.temp}. Soft profiles = vote fraction per category over K extractions.",
         "Decisive metric = CLEAN trap separation (every BAD < every GOOD), not separation alone.", "",
         "| pair | label | combined | dyn_sim | topo_sim |", "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['label']} | {r['combined']} | {r['dyn_sim']} | {r['topo_sim']} |")
    with open(f"{args.out}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"\nwrote {args.out}.json / {args.out}.md   (run again with a different --out to check cross-run stability)")


if __name__ == "__main__":
    main()
