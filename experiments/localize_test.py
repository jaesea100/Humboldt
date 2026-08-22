"""
localize_test.py — WHERE is the 0/60 failure? (judge vs representation vs corpus) — controlled, self-contained.

WHY (correcting an overreach): 0/60 GOOD only proves "near-zero end-to-end yield", NOT "corpus too small".
Four causes collapse to the same outcome: corpus sparsity / representation mismatch / query bias / judge
over-rejection. This localizes WITHOUT scaling anything, by testing each layer on KNOWN-good pairs:

  LAYER 1 — JUDGE: run the validated judge on the 9 real GOOD pairs (real text A vs B). High GOOD-rate =>
            judge is not over-strict. (Extends the Phase-0 3-positive calibration.)
  LAYER 2 — REPRESENTATION/MAC: embed all sides with the SAME bge the live MAC uses; for each GOOD pair,
            does its true partner rank above the surface-similar distractors? Tested on BOTH neutral_view
            (v2 MAC) and raw text (current-style). If the embedding can't rank true analogs above
            distractors, the live MAC can't either — REGARDLESS of corpus size.
  ELIMINATION: only if BOTH pass does "corpus sparsity" become the supported conclusion.

USAGE (DEEPSEEK_API_KEY + bge; PUZZLE_DEEPSEEK_MODEL optional):
  PUZZLE_DEEPSEEK_MODEL=deepseek-v4-flash venv/bin/python experiments/localize_test.py --pairs experiments/collapse_pairs.json --out experiments/localize

Version Log
  0.1  2026-06-28  Claude (Cowork)  Initial. Judge-layer GOOD-rate on real pairs + embedding recall@k of true
                   partners among distractors (neutral_view and raw text). Reuses mechanic_extract + judge.
"""

import os, json, argparse, sys, importlib.util
import numpy as np
from sentence_transformers import SentenceTransformer

def _imp(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
_mx = _imp("mechanic_extract")
_judge = _imp("match_fidelity_judge")


def cos_matrix(V):
    V = np.array(V, float); V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    return V @ V.T


def main():
    ap = argparse.ArgumentParser(description="Localize the 0/60 failure: judge vs representation.")
    ap.add_argument("--pairs", default="experiments/collapse_pairs.json")
    ap.add_argument("--out", default="experiments/localize")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set"); sys.exit(1)

    pairs = json.load(open(args.pairs))["pairs"]
    print("loading bge-large…"); model = SentenceTransformer("BAAI/bge-large-en-v1.5")

    # build side list (extract neutral_view once per side) and run the judge per pair
    sides, judged = [], []
    for p in pairs:
        ga = _mx.normalize_graph(_mx.extract_one("", p["a"]["text"]))
        gb = _mx.normalize_graph(_mx.extract_one("", p["b"]["text"]))
        ai = len(sides); sides.append({"key": p["id"] + "_a", "pair": p["id"], "label": p["label"],
                                       "raw": p["a"]["text"], "nv": ga.get("neutral_view", "") or p["a"]["text"]})
        bi = len(sides); sides.append({"key": p["id"] + "_b", "pair": p["id"], "label": p["label"],
                                       "raw": p["b"]["text"], "nv": gb.get("neutral_view", "") or p["b"]["text"]})
        # LAYER 1 — judge on the real text pair
        rec = {"field": p["a"]["domain"], "question": p["a"]["text"], "match_title": "", "match_domain": p["b"]["domain"],
               "abstract": p["b"]["text"], "engine_shared_structure": ""}
        j = _judge.judge_one(rec)
        judged.append({"id": p["id"], "label": p["label"], "verdict": j.get("verdict"),
                       "same_mechanism": j.get("same_mechanism"), "ai": ai, "bi": bi})

    # LAYER 2 — embedding recall: for each GOOD pair, rank of the true partner among all other sides
    nv = cos_matrix(model.encode([s["nv"] for s in sides]).tolist())
    raw = cos_matrix(model.encode([s["raw"] for s in sides]).tolist())
    def rank_of_partner(M, qi, ti):
        order = np.argsort(-M[qi]); order = [j for j in order if j != qi]
        return order.index(ti) + 1
    for jd in judged:
        jd["nv_rank"] = rank_of_partner(nv, jd["ai"], jd["bi"])
        jd["raw_rank"] = rank_of_partner(raw, jd["ai"], jd["bi"])

    good = [j for j in judged if j["label"].startswith("GOOD")]
    bad = [j for j in judged if j["label"].startswith("BAD")]

    print("\n=== LAYER 1 — JUDGE on real GOOD pairs (want mostly GOOD) ===")
    for j in good:
        print(f"  {j['verdict']:6} sm={j['same_mechanism']}  {j['id']}")
    g_good = sum(1 for j in good if j["verdict"] == "GOOD")
    b_rej = sum(1 for j in bad if j["verdict"] != "GOOD")
    print(f"  judge GOOD-rate on real analogies: {g_good}/{len(good)} ; trap-reject: {b_rej}/{len(bad)}")

    print("\n=== LAYER 2 — embedding recall of TRUE partner (rank=1 is best; total sides={}) ===".format(len(sides)))
    for j in good:
        print(f"  {j['id']:34} neutral_view_rank={j['nv_rank']:2}  raw_text_rank={j['raw_rank']:2}")
    def recall_at(js, k, key): return sum(1 for j in js if j[key] <= k)
    print(f"  neutral_view recall@1={recall_at(good,1,'nv_rank')}/{len(good)} "
          f"@3={recall_at(good,3,'nv_rank')}/{len(good)} @5={recall_at(good,5,'nv_rank')}/{len(good)}")
    print(f"  raw_text     recall@1={recall_at(good,1,'raw_rank')}/{len(good)} "
          f"@3={recall_at(good,3,'raw_rank')}/{len(good)} @5={recall_at(good,5,'raw_rank')}/{len(good)}")

    # ── KEY SIGNAL (per critique): distribution SEPARATION, not recall@k ──
    # On the SAME neutral_view embedding: do TRUE-analog partner sims separate from SURFACE-trap partner
    # sims and from random distractor sims? Overlap => representation collapse regardless of recall.
    import statistics as st
    good_pair = [float(nv[j["ai"], j["bi"]]) for j in good]
    bad_pair = [float(nv[j["ai"], j["bi"]]) for j in bad]
    distract = []
    for j in judged:
        for k in range(len(sides)):
            if k not in (j["ai"], j["bi"]):
                distract.append(float(nv[j["ai"], k]))
    def desc(xs): return f"mean {round(st.mean(xs),3)} sd {round(st.pstdev(xs),3)} [{round(min(xs),3)}..{round(max(xs),3)}]"
    print("\n=== KEY SIGNAL — similarity DISTRIBUTIONS (neutral_view embedding) ===")
    print(f"  GOOD-pair (true analogs):   {desc(good_pair)}")
    print(f"  BAD-pair  (surface traps):  {desc(bad_pair)}")
    print(f"  distractor (random others): {desc(distract)}")
    margin_gb = round(st.mean(good_pair) - st.mean(bad_pair), 3)
    # PRIMARY separability metric: P(GOOD > BAD) over all paired comparisons (~AUC; scale-robust).
    # 0.5 = no structure (coin flip) | 0.7 = weak/usable | 0.85 = strong separability.
    comps = [(g > b) for g in good_pair for b in bad_pair]
    p_gb = round(sum(comps) / len(comps), 3) if comps else None
    overlap = round(sum(1 for b in bad_pair if b >= min(good_pair)) / max(1, len(bad_pair)), 2)
    print(f"  *** P(GOOD-pair sim > BAD-pair sim) = {p_gb} ***  (0.5=no structure, 0.7=weak, 0.85=strong)")
    print(f"  (margin {margin_gb}, BAD>=weakest-GOOD {overlap} — symptoms, secondary to P above)")

    # ── FAILURE REGIME (compositional; this is constraint-structure evidence, NOT a ranked bug list) ──
    judge_ok = g_good >= 0.6 * len(good)
    sep = (p_gb is not None and p_gb >= 0.7)
    print("\n=== FAILURE REGIME (read as a profile, not a single root cause) ===")
    print(f"  judge: accepts {g_good}/{len(good)} real analogies, rejects {b_rej}/{len(bad)} traps "
          f"-> {'sane' if judge_ok else 'OVER-STRICT'}")
    print(f"  representation: P(GOOD>BAD)={p_gb} -> {'separates' if sep else 'WEAK/COLLAPSED'}")
    if not sep and judge_ok:
        regime = "A (representation-limited): embedding ~can't separate analogs from traps; judge sane -> redesign REPRESENTATION/ONTOLOGY (not a model swap, not corpus)."
    elif sep and not judge_ok:
        regime = "B (gate-limited): embedding separates but judge rejects real analogs -> TUNE the judge rubric/threshold."
    elif sep and judge_ok:
        regime = "D-candidate (only now is corpus plausible): both layers healthy on labels -> test LIVE retrieval; if it still fails, corpus density is the constraint."
    else:
        regime = "A+B compound: weak separation AND strict judge -> multiplicative collapse; representation first, then gate."
    print(f"  -> REGIME {regime}")
    print("  REGIME C (Pass2/Pass3 compression instability) is NOT isolated here — its signature is GOOD-pair")
    print("           separability that VARIES across re-runs (cf. the tag-instability we already found). Re-run to check.")
    print("  CAVEATS: (1) this measures the v2 neutral_view rep + judge, NOT the live Pass2/Pass3 that produced 0/60;")
    print("           (2) low P(GOOD>BAD) may be label/abstraction mismatch, not a 'broken' embedding;")
    print("           (3) treat this as evidence of CONSTRAINT STRUCTURE, not a root-cause ranking.")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"judged": judged, "good_pair_sims": good_pair, "bad_pair_sims": bad_pair,
                   "distractor_mean": round(st.mean(distract), 4), "margin_good_bad": margin_gb,
                   "judge_good_rate": f"{g_good}/{len(good)}"}, f, indent=2)
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()
