"""
triple_test.py — does multi-vector TRIPLE late-interaction beat the single neutral_view cosine?

WHY (resolves the external-LLM fork)
  ChatGPT + Perplexity both argued the single sentence-vector is the limit: distribute the representation.
  Perplexity's concrete proposal = represent each paper as a SET of causal triples and score by late
  interaction (max-sim over triples), like ColBERT but over causal units instead of tokens. The claim:
  a surface trap aligns on only 1-2 weak triples, while a real analogy aligns across the whole chain.
  This test checks that claim on our labeled pairs, head-to-head vs the single neutral_view cosine.

REPRESENTATION (deliberately ENTITY-FREE — no domain nouns leak in)
  Each triple's text = the activity verb phrase + its dynamics, e.g. "amplify ; dynamics: threshold,
  positive_feedback". Entities are dropped entirely; structure (activity + dynamics, across the set) is
  what we embed and align. This is the purest test of "distributed structural fingerprint".

USAGE (needs DEEPSEEK_API_KEY; loads bge-large):
  venv/bin/python experiments/triple_test.py --pairs experiments/collapse_pairs.json --out experiments/triples

OUTPUT
  console + <out>.md/.json: per-pair triple_align vs neutral_cos, and GOOD-vs-BAD separation for each,
  plus whether triple_align cleanly separates traps (every BAD below every GOOD).

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. Reuses mechanic_extract; entity-free activity+dynamics triples;
                   symmetric late-interaction (mean of max-sim both directions) vs neutral_view cosine.
"""

import os, json, argparse, sys, importlib.util
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "mechanic_extract", os.path.join(os.path.dirname(__file__), "mechanic_extract.py"))
_mx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mx)
from sentence_transformers import SentenceTransformer


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 4)


def triples_of(g):
    """Entity-FREE structural triples: activity phrase + its dynamics. No domain nouns."""
    out = []
    for r in (g.get("relations") or []):
        act = (r.get("activity") or "").strip()
        if not act:
            continue
        dyn = [d for d in (r.get("dynamics") or []) if d and d != "none"]
        out.append(act + (" ; dynamics: " + ", ".join(dyn) if dyn else ""))
    return out


def late_interaction(A, B):
    """Symmetric ColBERT-style max-sim: mean over A of best match in B, averaged with the reverse."""
    if not A or not B:
        return None
    A, B = np.array(A), np.array(B)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = A @ B.T
    return round(float((S.max(axis=1).mean() + S.max(axis=0).mean()) / 2), 4)


def main():
    ap = argparse.ArgumentParser(description="Triple late-interaction vs single neutral_view cosine.")
    ap.add_argument("--pairs", default="experiments/collapse_pairs.json")
    ap.add_argument("--out", default="experiments/triples")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (.env)"); sys.exit(1)

    print("loading bge-large…")
    model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    pairs = json.load(open(args.pairs))["pairs"]

    rows = []
    for p in pairs:
        ga = _mx.normalize_graph(_mx.extract_one("", p["a"]["text"]))
        gb = _mx.normalize_graph(_mx.extract_one("", p["b"]["text"]))
        ta, tb = triples_of(ga), triples_of(gb)
        va = model.encode(ta).tolist() if ta else []
        vb = model.encode(tb).tolist() if tb else []
        tri = late_interaction(va, vb)
        nva, nvb = ga.get("neutral_view", ""), gb.get("neutral_view", "")
        ncos = cosine(model.encode(nva), model.encode(nvb)) if (nva and nvb) else None
        rows.append({"id": p["id"], "label": p["label"], "triple_align": tri, "neutral_cos": ncos,
                     "n_triples_a": len(ta), "n_triples_b": len(tb), "a_triples": ta, "b_triples": tb})
        print(f"  [{p['label']:16}] {p['id']:34} triple_align={tri}  neutral_cos={ncos}  (nA={len(ta)},nB={len(tb)})")

    good = [r for r in rows if r["label"].startswith("GOOD")]
    bad = [r for r in rows if r["label"] == "BAD"]
    def m(xs, k): return round(sum(x[k] for x in xs if x[k] is not None) / len(xs), 4) if xs else None
    tri_sep = round(m(good, "triple_align") - m(bad, "triple_align"), 4)
    ncos_sep = round(m(good, "neutral_cos") - m(bad, "neutral_cos"), 4)
    # clean separation = every BAD strictly below every GOOD on triple_align
    bad_max = max((r["triple_align"] for r in bad if r["triple_align"] is not None), default=None)
    good_min = min((r["triple_align"] for r in good if r["triple_align"] is not None), default=None)
    clean = (bad_max is not None and good_min is not None and bad_max < good_min)

    print("\n=== SEPARATION (GOOD mean − BAD mean) ===")
    print(f"  triple_align: GOOD {m(good,'triple_align')} − BAD {m(bad,'triple_align')} = {tri_sep}")
    print(f"  neutral_cos : GOOD {m(good,'neutral_cos')} − BAD {m(bad,'neutral_cos')} = {ncos_sep}")
    print(f"  triple beats neutral? {tri_sep > ncos_sep}")
    print(f"  CLEAN separation (every BAD < every GOOD on triple_align)? {clean}  "
          f"(BAD max {bad_max} vs GOOD min {good_min})")
    print("  NOTE: run 2-3x to also check triple_align is more STABLE across runs than the tags were.")

    L = ["# Triple late-interaction vs single neutral_view cosine", "",
         f"**triple_align separation {tri_sep}** vs **neutral_cos separation {ncos_sep}** — "
         f"triple {'beats' if tri_sep>ncos_sep else 'does NOT beat'} single-vector.",
         f"Clean separation (every BAD < every GOOD): **{clean}** (BAD max {bad_max} / GOOD min {good_min}).", "",
         "| pair | label | triple_align | neutral_cos |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['label']} | {r['triple_align']} | {r['neutral_cos']} |")
    with open(f"{args.out}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    with open(f"{args.out}.json", "w") as f:
        json.dump({"rows": rows, "triple_sep": tri_sep, "neutral_sep": ncos_sep, "clean": clean}, f, indent=2)
    print(f"\nwrote {args.out}.json / {args.out}.md")


if __name__ == "__main__":
    main()
