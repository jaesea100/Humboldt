#!/usr/bin/env python3
"""
weight_sweep.py — fusion-weight diagnostic for Puzzle retrieval.

Question it answers: how much retrieval signal lives in each vector space
(P2 / P3 / Pass-1 causal_summary), and what fusion weights maximize
mechanism-family accuracy WITHOUT collapsing cross-domain diversity.

Why this exists: the live server fuses 0.45*P2 + 0.55*P3 and ignores
vector_causal_summary entirely. This script replays the stress queries
locally, scores them against all THREE stored spaces, and sweeps the
weights so the choice rests on numbers, not intuition.

Runs on YOUR machine (needs the bge model + Supabase creds in .env).
The sandbox can't reach HuggingFace or Supabase, so it couldn't run there.

Usage:
    python weight_sweep.py                 # full grid, raw queries (rewrite=False path)
    python weight_sweep.py --refresh        # re-pull vectors from Supabase (else cached .npy)
    python weight_sweep.py --grid coarse|fine

Note on the rewrite lever (the OTHER experiment): this script embeds queries
RAW, matching the server's rewrite=False path — which is how categories A/E
(incl. A2, E3) are actually scored. To test rewrite, flip `use_rewrite` in
stress_test_base.py line ~489 to always-True and re-run the harness.
Keep the two experiments separate so you know which lever moved the number.


NO LONGER RUNNABLE (2026-08-23). This script reads embeddings.vector_causal_summary,
which was dropped in migration 016. It is kept because the *story* matters, not the
output: its objective was mech_acc, and vector_p3 embeds a sentence that is a pure
function of mechanism_family -- so the objective rewarded the leg encoding its own
answer and was maximised by pushing that leg to 1.0 regardless of retrieval quality.
Every number it ever produced was an artefact. Use cocitation_weight_sweep.py.
"""
import os, sys, time, argparse
import numpy as np

try:
    from dotenv import load_dotenv; load_dotenv(".env")
    from supabase import create_client
    from sentence_transformers import SentenceTransformer
    from stress_test_base import build_test_cases
except Exception as e:
    sys.exit(f"Missing dep or file: {e}\nRun from the puzzle/ dir with the venv active.")

MODEL = "BAAI/bge-large-en-v1.5"
CACHE = "_sweep_vectors.npz"
TOPK, POOL = 10, 50          # match server: MAX results, candidate pool
MAX_PER_DOMAIN = 3           # match server diversity cap


PAGE = 200   # small pages: 1000-row vector pulls trip PostgREST's statement timeout


def _page(sb, table, sel, page=1000):
    """Paginated select, ordered by paper_id for stable paging, with retry."""
    rows, off = [], 0
    while True:
        for attempt in range(4):
            try:
                b = (sb.table(table).select(sel).order("paper_id")
                       .range(off, off + page - 1).execute().data)
                break
            except Exception as e:
                if attempt == 3: raise
                time.sleep(1.5 * (attempt + 1))
        rows += b
        if len(b) < page: break
        off += page
    return rows


def _to_mat(rows, key):
    out = np.zeros((len(rows), 1024), dtype=np.float32)
    for i, r in enumerate(rows):
        v = r[key]
        out[i] = np.fromstring(v.strip("[]"), sep=",") if isinstance(v, str) else np.array(v)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def pull_vectors(sb):
    """Pull each vector column separately in small pages (timeout-safe), align by paper_id."""
    print("  fetching labels...")
    fam_rows = _page(sb, "pass_3", "paper_id, mechanism_family")
    dom_rows = _page(sb, "papers", "paper_id, domain")
    fam_map = {r["paper_id"]: (r.get("mechanism_family") or "?") for r in fam_rows}
    dom_map = {r["paper_id"]: (r.get("domain") or "?") for r in dom_rows}

    mats = {}
    for col in ("vector_canonical", "vector_p3", "vector_causal_summary"):
        print(f"  fetching {col} ...")
        rows = _page(sb, "embeddings", f"paper_id, {col}", page=PAGE)
        rows = [r for r in rows if r.get(col) is not None]
        ids = [r["paper_id"] for r in rows]
        mats[col] = (_to_mat(rows, col), ids)

    # align all three to the canonical id order
    base_ids = mats["vector_canonical"][1]
    idx = {pid: i for i, pid in enumerate(base_ids)}
    def aligned(col):
        m, ids = mats[col]
        out = np.zeros((len(base_ids), 1024), dtype=np.float32)
        for i, pid in enumerate(ids):
            if pid in idx: out[idx[pid]] = m[i]
        return out
    P2 = mats["vector_canonical"][0]
    P3 = aligned("vector_p3")
    CS = aligned("vector_causal_summary")
    fam = np.array([fam_map.get(i, "?") for i in base_ids])
    dm  = np.array([dom_map.get(i, "?") for i in base_ids])
    return P2, P3, CS, fam, dm, np.array(base_ids)


def diversify(order, dm, k=TOPK, cap=MAX_PER_DOMAIN):
    """Apply MAX_PER_DOMAIN cap after ranking (server behavior)."""
    seen, out = {}, []
    for idx in order:
        d = dm[idx]
        if seen.get(d, 0) >= cap: continue
        seen[d] = seen.get(d, 0) + 1
        out.append(idx)
        if len(out) == k: break
    return out


def evaluate(weights, qvecs, P2, P3, CS, fam, dm, tests):
    """Return (mech_acc, avg_unique_domains, per_test_mech)."""
    w2, w3, wc = weights
    mech, uniq, per = [], [], {}
    for t, q in zip(tests, qvecs):
        s = w2 * (P2 @ q) + w3 * (P3 @ q) + wc * (CS @ q)
        order = np.argsort(-s)[:POOL]
        top = diversify(order, dm)
        top5 = top[:5]
        hit = np.mean([fam[i].lower() == t["target"].lower() for i in top5]) if top5 else 0.0
        mech.append(hit)
        uniq.append(len(set(dm[i] for i in top)))
        per[t["description"].split(":")[0]] = round(hit, 2)
    return round(float(np.mean(mech)), 3), round(float(np.mean(uniq)), 2), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--grid", choices=["coarse", "fine"], default="coarse")
    args = ap.parse_args()

    if args.refresh or not os.path.exists(CACHE):
        print("Pulling vectors from Supabase (one-time, ~1-2 min)...")
        sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
        P2, P3, CS, fam, dm, ids = pull_vectors(sb)
        np.savez_compressed(CACHE, P2=P2, P3=P3, CS=CS, fam=fam, dm=dm, ids=ids)
    else:
        z = np.load(CACHE, allow_pickle=True)
        P2, P3, CS, fam, dm = z["P2"], z["P3"], z["CS"], z["fam"], z["dm"]
    print(f"Loaded {P2.shape[0]} papers x 3 spaces.")

    tests = build_test_cases()
    print(f"Embedding {len(tests)} stress queries with {MODEL} ...")
    model = SentenceTransformer(MODEL)
    qvecs = model.encode([t["query"] for t in tests], normalize_embeddings=True)

    if args.grid == "fine":
        steps = [i / 10 for i in range(0, 11)]
    else:
        steps = [0.0, 0.25, 0.5, 0.75, 1.0]
    grid = [(w2, w3, round(1 - w2 - w3, 3))
            for w2 in steps for w3 in steps if 0 <= 1 - w2 - w3 <= 1.0001]

    print("\n  P2    P3   causal | mech_acc  uniq_dom | A2   E3")
    print("  " + "-" * 52)
    rows = []
    for w in grid:
        macc, ud, per = evaluate(w, qvecs, P2, P3, CS, fam, dm, tests)
        rows.append((w, macc, ud, per))
        print(f"  {w[0]:.2f} {w[1]:.2f}  {w[2]:.2f}  |  {macc:.3f}    {ud:.2f}   | "
              f"{per.get('A2','-'):>4} {per.get('E3','-'):>4}")

    best = max(rows, key=lambda r: r[1])
    print(f"\nBest mech_acc: weights P2={best[0][0]} P3={best[0][1]} causal={best[0][2]} "
          f"-> {best[1]:.3f}  (current server = 0.45/0.55/0.0)")
    print("Watch uniq_dom: if the best mech_acc weight tanks domain diversity, "
          "it's buying the proxy by killing the cross-domain property. Judge both.")


if __name__ == "__main__":
    main()
