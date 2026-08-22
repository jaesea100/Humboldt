"""
funnel_survival.py — RANK-TRAJECTORY instrumentation across the retrieval funnel (no DB writes).

WHY (per review): retrieval is a lossy, non-linear funnel (per-leg retrieval -> fusion -> pre-cap POOL ->
domain cap / rerank -> top-k). Survival booleans are too coarse and conflate ranking-pressure with
selection-distortion. The diagnostic variable is the PRE-CAP RANK trajectory + its STABILITY across runs.

KEY REFRAMES (corrections):
  - Self-retrieval is NOT a ground-truth oracle in an abstraction system. A paper failing to retrieve
    ITSELF VERBATIM can be CORRECT (structure-first embedding discards surface anchors; over-lexical
    embeddings would pass verbatim yet fail cross-domain). So verbatim is a non-oracle STRESS signal only.
  - The meaningful test is the neutral_view (mechanism) query: can the system rank a paper by its OWN
    abstracted mechanism? That's a NECESSARY (not sufficient) condition for cross-domain analog recall.

METRICS (per paper, neutral_view query repeated K times with fresh extractions):
  pre_cap_rank  mean & std  (std = upstream/extraction/fusion/qnorm instability)
  post_cap_rank             (vs pre_cap_rank -> did the cap/rerank displace it?)
  pool_size

REGIMES (the separable answer space):
  REPRESENTATION-LIMITED : pre_cap_rank deep/absent (system can't rank a paper by its own mechanism)
  POLICY-LIMITED         : pre_cap_rank high (near top) but missing post-cap (cap/diversity evicted it)
  UNSTABLE               : pre_cap_rank std large across re-runs (fusion/qnorm/extraction nondeterminism)

RUN TWICE to ablate policy (restart server between; compare):
  ON  (default config)
  OFF : PUZZLE_MAX_PER_DOMAIN=50 PUZZLE_QNORM=off uvicorn server:app ...   (--out funnel_off)

USAGE:  venv/bin/python experiments/funnel_survival.py --n 12 --top-k 30 --k 3 --out experiments/funnel_on

Version Log
  0.1  2026-06-28  Claude (Cowork)  Survival-flag version.
  0.2  2026-06-28  Claude (Cowork)  Reworked to RANK TRAJECTORIES + stability per review: pre-cap rank
                   mean/std over K extractions, post-cap shift, 3 regimes; verbatim demoted to non-oracle.
"""

import os, json, argparse, sys, importlib.util, statistics as st
try:
    import httpx as _http
    def _post(u, p): return _http.post(u, json=p, timeout=90.0).json()
    def _get(u): return _http.get(u, timeout=10.0)
except Exception:
    import requests as _http
    def _post(u, p): return _http.post(u, json=p, timeout=90.0).json()
    def _get(u): return _http.get(u, timeout=10.0)

_spec = importlib.util.spec_from_file_location(
    "mechanic_extract", os.path.join(os.path.dirname(__file__), "mechanic_extract.py"))
_mx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mx)


def trace(server, query, pid, title, top_k):
    """(pre_cap_rank, post_cap_rank, pool_size). None = absent at that stage."""
    data = _post(f"{server}/query", {"query": query, "top_k": top_k, "explain": False, "debug_pool": True})
    pool = data.get("pool_debug") or []
    results = data.get("results") or []
    pre = next((d["rank"] for d in pool if d.get("paper_id") == pid), None)
    post = None
    for i, r in enumerate(results):
        if r.get("paper_id") == pid or (title and r.get("title", "")[:50] == title[:50]):
            post = i; break
    return pre, post, len(pool)


def regime(pre_list, post, pool_size):
    present = [r for r in pre_list if r is not None]
    if not present:
        return "REPRESENTATION-LIMITED"          # never ranks within the fused pool, on any run
    mean_pre = st.mean(present)
    std_pre = st.pstdev(present) if len(present) > 1 else 0.0
    if std_pre >= max(3.0, 0.25 * pool_size):
        return "UNSTABLE"                         # pre-cap rank swings across runs -> fusion/qnorm/extraction noise
    if mean_pre <= 0.2 * pool_size and post is None:
        return "POLICY-LIMITED"                   # consistently high pre-cap but evicted before top-k
    if mean_pre >= 0.5 * pool_size:
        return "REPRESENTATION-LIMITED"           # ranks deep in the pool by its own mechanism
    return "OK" if post is not None else "POLICY-LIMITED"


def main():
    ap = argparse.ArgumentParser(description="Funnel rank-trajectory instrumentation (no DB writes).")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--k", type=int, default=3, help="re-extractions of neutral_view (stability)")
    ap.add_argument("--out", default="experiments/funnel_on")
    args = ap.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set"); sys.exit(1)
    try:
        if _get(f"{args.server}/health").status_code != 200:
            print("error: server not healthy"); sys.exit(1)
    except Exception as e:
        print(f"error: cannot reach server ({e})"); sys.exit(1)

    from supabase import create_client
    sb = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
    papers = sb.table("papers").select("paper_id, title, abstract, domain").limit(args.n).execute().data
    print(f"tracing {len(papers)} papers (neutral_view query x{args.k}; verbatim once as non-oracle stress)…")

    rows = []
    for p in papers:
        pid, title, abs_ = p["paper_id"], p.get("title", ""), p.get("abstract", "") or ""
        # verbatim: non-oracle stress (failure may indicate good abstraction, not a bug)
        vb_pre, vb_post, pool_size = trace(args.server, abs_[:2000], pid, title, args.top_k)
        # neutral_view: K fresh extractions -> rank trajectory + stability
        nv_pre = []
        for _ in range(args.k):
            nv = _mx.normalize_graph(_mx.extract_one(title, abs_)).get("neutral_view", "") or abs_
            pre, post, pool_size = trace(args.server, nv, pid, title, args.top_k)
            nv_pre.append(pre)
        # last run's post as representative post-cap position
        nv_post = post
        present = [r for r in nv_pre if r is not None]
        reg = regime(nv_pre, nv_post, pool_size or 1)
        rows.append({"paper_id": pid, "domain": p.get("domain"), "title": title[:48],
                     "verbatim_pre": vb_pre, "verbatim_post": vb_post,
                     "nv_pre_ranks": nv_pre,
                     "nv_pre_mean": round(st.mean(present), 1) if present else None,
                     "nv_pre_std": round(st.pstdev(present), 1) if len(present) > 1 else 0.0,
                     "nv_post": nv_post, "pool_size": pool_size, "regime": reg})
        print(f"  [{p.get('domain',''):16}] {reg:22} nv_pre={nv_pre} (mean {rows[-1]['nv_pre_mean']},std {rows[-1]['nv_pre_std']}) "
              f"nv_post={nv_post} | verbatim pre={vb_pre} post={vb_post} | {title[:34]}")

    from collections import Counter
    print("\n=== FUNNEL RANK-TRAJECTORY PROFILE (pool_size≈{}) ===".format(rows[0]["pool_size"] if rows else "?"))
    print(f"  regime mix (neutral_view): {dict(Counter(r['regime'] for r in rows))}")
    print("  REPRESENTATION-LIMITED -> system can't rank a paper by its own mechanism (fix MAC representation)")
    print("  POLICY-LIMITED         -> high pre-cap rank but cap/diversity evicts it (run --out funnel_off to quantify)")
    print("  UNSTABLE               -> pre-cap rank swings across re-runs (fusion/qnorm/extraction nondeterminism)")
    print("  NOTE: verbatim failures are NOT necessarily bugs — in a structure-first system they can indicate")
    print("        correct (non-lexical) abstraction. Read neutral_view regimes as the real signal.")

    with open(f"{args.out}.json", "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()
