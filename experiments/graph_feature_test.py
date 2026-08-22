"""
graph_feature_test.py — FAC tier 2: does DETERMINISTIC graph structure separate the both-axes traps
that coarse topology/dynamics tags could not?

WHY (unanimous next step after kcons2)
  embeddings = recall only (~0.12); coarse soft-categorical = useful prefilter but leaks "same coarse
  bucket, different organization" traps (electric-current vs ocean-current 0.90; pendulum vs business
  cycle 0.71). Those differ in STRUCTURE, not shape/behavior labels. So compute structure directly from
  the extracted causal graph (NetworkX), not from text or labels.

WHAT IT COMPUTES (per paper side, from the extracted relations as a directed graph)
  has_cycle (feedback present?), branching (any node out-degree>=2?), converging (any in-degree>=2?),
  mean_out, mean_in, density. These are domain-free structural invariants — no cross-paper entity
  alignment needed; only within-paper entity normalization (lower/strip) so a paper's own graph connects.

SCORING
  graph_sim = cosine over z-normalized feature vectors of the two sides. Also prints the raw invariants
  so the trap-killers are visible (e.g. linear vs cyclic; linear-chain vs branching). Reports GOOD-vs-BAD
  separation and, specifically, whether the 4 both-axes leakers now get LOW graph_sim.

USAGE (needs DEEPSEEK_API_KEY; PUZZLE_DEEPSEEK_MODEL optional; networkx required):
  PUZZLE_DEEPSEEK_MODEL=deepseek-v4-flash venv/bin/python experiments/graph_feature_test.py --pairs experiments/collapse_pairs.json --out experiments/graphfeat

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. NetworkX structural invariants from extracted graphs;
                   z-normalized cosine; reports raw invariants + both-axes-trap separation. Single
                   extraction per side (temp 0); note: small/noisy graphs -> consider K later.
"""

import os, json, argparse, sys, importlib.util
import networkx as nx
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "mechanic_extract", os.path.join(os.path.dirname(__file__), "mechanic_extract.py"))
_mx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mx)

BOTH_AXES_LEAKERS = {"goldman_granular_vs_capillary", "trap_electric_current_vs_ocean_current",
                     "hard_pendulum_vs_business_cycle", "hard_dominoes_vs_epidemic_branch",
                     "hard_fire_front_vs_ponzi", "hard_thermostat_vs_glycolysis_osc"}

FEATS = ["has_cycle", "branching", "converging", "mean_out", "mean_in", "density"]


def build_graph(g):
    G = nx.DiGraph()
    for r in (g.get("relations") or []):
        s = (r.get("src") or "").strip().lower()
        d = (r.get("dst") or "").strip().lower()
        if s and d and s != d:
            G.add_edge(s, d)
        elif s and d and s == d:           # self-loop = explicit feedback on one node
            G.add_edge(s, d)
    return G


def features(G):
    n = G.number_of_nodes()
    if n == 0:
        return {k: 0.0 for k in FEATS}
    outdeg = [d for _, d in G.out_degree()]
    indeg = [d for _, d in G.in_degree()]
    has_cycle = 0.0 if nx.is_directed_acyclic_graph(G) else 1.0
    return {
        "has_cycle": has_cycle,
        "branching": 1.0 if (max(outdeg) if outdeg else 0) >= 2 else 0.0,
        "converging": 1.0 if (max(indeg) if indeg else 0) >= 2 else 0.0,
        "mean_out": sum(outdeg) / n,
        "mean_in": sum(indeg) / n,
        "density": nx.density(G) if n > 1 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Graph-feature FAC tier: structural invariants vs both-axes traps.")
    ap.add_argument("--pairs", default="experiments/collapse_pairs.json")
    ap.add_argument("--out", default="experiments/graphfeat")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (.env)"); sys.exit(1)

    pairs = json.load(open(args.pairs))["pairs"]
    rows = []
    for p in pairs:
        ga = _mx.normalize_graph(_mx.extract_one("", p["a"]["text"]))
        gb = _mx.normalize_graph(_mx.extract_one("", p["b"]["text"]))
        fa, fb = features(build_graph(ga)), features(build_graph(gb))
        rows.append({"id": p["id"], "label": p["label"], "fa": fa, "fb": fb})
        print(f"  [{p['label']:16}] {p['id']:34} "
              f"A(cyc={fa['has_cycle']:.0f},br={fa['branching']:.0f},conv={fa['converging']:.0f},mo={fa['mean_out']:.2f}) "
              f"B(cyc={fb['has_cycle']:.0f},br={fb['branching']:.0f},conv={fb['converging']:.0f},mo={fb['mean_out']:.2f})")

    # z-normalize each feature across all 2N graphs, then cosine per pair
    allvecs = []
    for r in rows:
        allvecs.append([r["fa"][k] for k in FEATS]); allvecs.append([r["fb"][k] for k in FEATS])
    A = np.array(allvecs, dtype=float)
    mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1.0
    def z(f): return [(f[k] - mu[i]) / sd[i] for i, k in enumerate(FEATS)]
    def cos(a, b):
        a, b = np.array(a), np.array(b)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return round(float(a @ b / (na * nb)), 4) if na and nb else 0.0
    for r in rows:
        r["graph_sim"] = cos(z(r["fa"]), z(r["fb"]))

    good = [r for r in rows if r["label"].startswith("GOOD")]
    bad = [r for r in rows if r["label"].startswith("BAD")]
    def m(xs): return round(sum(x["graph_sim"] for x in xs) / len(xs), 4) if xs else None
    print(f"\n=== graph_sim: GOOD {m(good)} − BAD {m(bad)} = {round(m(good)-m(bad),4)} ===")
    gmin = min(r["graph_sim"] for r in good)
    leaks = [r["id"] for r in bad if r["graph_sim"] >= gmin]
    print(f"  CLEAN trap separation? {max(r['graph_sim'] for r in bad) < gmin}  (BAD max {max(r['graph_sim'] for r in bad)} vs GOOD min {gmin})")
    print(f"  traps still leaking: {leaks or 'none'}")
    print("\n=== both-axes leakers (did graph structure crack them?) ===")
    for r in rows:
        if r["id"] in BOTH_AXES_LEAKERS:
            print(f"  {r['id']:34} graph_sim={r['graph_sim']}  "
                  f"(A cyc={r['fa']['has_cycle']:.0f} br={r['fa']['branching']:.0f} / B cyc={r['fb']['has_cycle']:.0f} br={r['fb']['branching']:.0f})")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()
