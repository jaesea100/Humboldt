"""Tune fusion weights against REAL cross-field ground truth, not mech_acc.

WHY THIS REPLACES weight_sweep.py
---------------------------------
weight_sweep.py maximises `mech_acc` -- whether results share the query's
`pass_3.mechanism_family` (it builds fam_map from that column, line ~77, and
takes the argmax at line ~172). But `vector_p3` IS an embedding of
`canonical_sentence_p3`, which is a pure function of mechanism_family plus the
other P3 fields.

So the objective rewards the leg that encodes the answer to the objective.
Maximising family agreement by up-weighting the family vector is circular, and
it is satisfied by w_P3 -> 1 regardless of whether retrieval improves. The tell
is in server.py's own comment: the grid maximum was P3=0.70, drifting past the
shipped 0.55. That number is an artefact of the objective, not a finding.

THE OBJECTIVE HERE
------------------
Positives are pairs (A, B) where:
  - a later paper C cites BOTH A and B          -> a human judged them related
  - A and B are in DIFFERENT `papers.domain`    -> cross-field by construction
  - neither A nor B cites the other             -> NEITHER AUTHOR FOUND IT

That is the closest public proxy for "a structural analogy the researcher would
have valued and did not have". Same construct Mercury's co-citation benchmark
used; that corpus overlaps Puzzle's by only 8/400 queries, so this rebuilds it
on Puzzle's own papers.

METHOD
  - Query = a corpus paper A, scored with ITS OWN vector per leg (the engine's
    "related" mode). Lexical leg uses A's title+abstract text.
  - Every leg is scored over the FULL corpus locally, so there is no top-k
    truncation and no zero-imputation confound -- unlike the live server, where
    that was a real defect. Weights tuned here are therefore an upper bound on
    what the truncated server will realise.
  - Each leg is z-normalised before fusion (legs are on incomparable scales:
    cosine ~0.45+-0.055 vs ts_rank_cd 1.4-3.8+-0.47).
  - Random search on the simplex (Dirichlet), which beats a 5-D grid at equal
    cost, plus every named preset evaluated explicitly for comparison.

Run:
    venv/bin/python cocitation_weight_sweep.py --build      # OpenAlex, free, ~5min
    venv/bin/python cocitation_weight_sweep.py --sweep      # needs re-embed done
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
REFS = HERE / "raw_cocit_refs.json"
PAIRS = HERE / "raw_cocit_pairs.json"
VECS = HERE / "raw_cocit_vectors.npz"
REPORT = HERE / "cocitation_weight_sweep_results.json"

# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

MAILTO = OPENALEX_MAILTO          # OpenAlex polite pool
# 2026-08-23: the causal leg was removed. embeddings.vector_causal_summary was
# dropped in migration 016 -- this script could no longer read it. Its measured
# contribution was negative anyway: causal_max scored recall@100 0.1134 against
# a 0.1194 baseline in the very run this script produced.
LEGS = ("p2", "p3", "abstract", "lexical")


def creds() -> tuple[str, str]:
    url = key = None
    for line in (HERE / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("SUPABASE_URL="):
            url = line.split("=", 1)[1].strip().strip('"').strip("'")
        elif line.startswith(("SUPABASE_SERVICE_KEY=", "SUPABASE_SERVICE_ROLE_KEY=")):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return url, key


def _page(url, key, table, select, extra=""):
    h = {"apikey": key, "Authorization": f"Bearer {key}"}
    rows, off = [], 0
    while True:
        q = f"{url}/rest/v1/{table}?select={urllib.parse.quote(select)}{extra}"
        req = urllib.request.Request(q, headers={**h, "Range": f"{off}-{off+999}"})
        b = json.loads(urllib.request.urlopen(req, timeout=120).read())
        rows += b
        if len(b) < 1000:
            return rows
        off += 1000


def build() -> None:
    """Fetch referenced_works from OpenAlex and derive cross-domain co-citations."""
    url, key = creds()
    papers = _page(url, key, "papers", "paper_id,domain,title")
    domain = {r["paper_id"]: (r.get("domain") or "?") for r in papers}
    corpus = set(domain)
    print(f"{len(corpus):,} corpus papers, {len(set(domain.values()))} domains")

    refs = json.loads(REFS.read_text()) if REFS.exists() else {}
    todo = [p for p in sorted(corpus) if p not in refs]
    print(f"{len(refs):,} already fetched | {len(todo):,} to fetch")

    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        ids = "|".join(chunk)
        u = ("https://api.openalex.org/works?per-page=50&select=id,referenced_works"
             f"&filter=openalex_id:{ids}&mailto={MAILTO}")
        try:
            with urllib.request.urlopen(u, timeout=90) as fh:
                data = json.loads(fh.read().decode())
            for w in data.get("results", []):
                pid = w["id"].rsplit("/", 1)[-1]
                refs[pid] = [r.rsplit("/", 1)[-1] for r in (w.get("referenced_works") or [])]
            for p in chunk:                    # record misses so we do not refetch
                refs.setdefault(p, [])
        except Exception as exc:               # noqa: BLE001
            print(f"  batch {i}: {type(exc).__name__} — {exc}", flush=True)
            time.sleep(3)
            continue
        if (i // 50) % 20 == 0:
            REFS.write_text(json.dumps(refs))
            print(f"  {len(refs):,}/{len(corpus):,} fetched", flush=True)
        time.sleep(0.12)
    REFS.write_text(json.dumps(refs))

    # Co-citation: for every citing paper C, all in-corpus pairs of its references.
    cites = {p: set(r) for p, r in refs.items()}
    cocit = defaultdict(set)
    for c, rs in cites.items():
        members = sorted(rs & corpus)
        if not (2 <= len(members) <= 60):      # >60 refs in-corpus = survey, too noisy
            continue
        for a in members:
            for b in members:
                if a < b:
                    cocit[a].add(b)
                    cocit[b].add(a)

    pairs = []
    for a, partners in cocit.items():
        pos = [b for b in partners
               if domain.get(b, "?") != domain.get(a, "?")      # cross-field
               and b not in cites.get(a, set())                  # a does not cite b
               and a not in cites.get(b, set())]                 # b does not cite a
        if pos:
            pairs.append({"id": a, "domain": domain[a], "positives": sorted(pos)})
    pairs.sort(key=lambda p: -len(p["positives"]))
    PAIRS.write_text(json.dumps(pairs, indent=1))
    tot = sum(len(p["positives"]) for p in pairs)
    print(f"\n{len(pairs):,} query papers with >=1 cross-domain co-cited partner "
          f"and no citation between them | {tot:,} positive pairs")
    print(f"wrote {PAIRS.name}")


def sweep(n_random: int, max_queries: int) -> None:
    import numpy as np

    url, key = creds()
    pairs = json.loads(PAIRS.read_text())

    if VECS.exists():
        d = np.load(VECS, allow_pickle=True)
        ids = d["ids"].tolist()
        M = {leg: d[leg] for leg in ("p2", "p3", "abstract")}
    else:
        cols = {"p2": "vector_canonical", "p3": "vector_p3",
                "abstract": "vector_abstract"}
        h = {"apikey": key, "Authorization": f"Bearer {key}"}
        ids, acc = [], {k: [] for k in cols}
        off = 0
        # 150 rows/page, not 400: three 1024-dim vector columns is ~5MB of JSON
        # per 400-row page and PostgREST returned HTTP 500 on it.
        PAGE = 150
        while True:
            sel = "paper_id," + ",".join(cols.values())
            q = f"{url}/rest/v1/embeddings?select={urllib.parse.quote(sel)}"
            req = urllib.request.Request(q, headers={**h,
                                                     "Range": f"{off}-{off+PAGE-1}"})
            b = None
            for attempt in range(5):
                try:
                    b = json.loads(urllib.request.urlopen(req, timeout=180).read())
                    break
                except Exception as exc:            # noqa: BLE001
                    if attempt == 4:
                        raise
                    print(f"    retry {attempt+1} at {off}: {type(exc).__name__}",
                          flush=True)
                    time.sleep(2 ** attempt)
            if not b:
                break
            for r in b:
                if any(not r.get(c) for c in cols.values()):
                    continue                    # need ALL legs so the pool is shared
                ids.append(r["paper_id"])
                for k, c in cols.items():
                    v = r[c]
                    acc[k].append(json.loads(v) if isinstance(v, str) else v)
            off += PAGE
            print(f"  {len(ids):,} papers with all 4 dense legs", flush=True)
            if len(b) < PAGE:
                break
        M = {}
        for k in cols:
            A = np.asarray(acc[k], dtype=np.float32)
            A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
            M[k] = A
        np.savez_compressed(VECS, ids=np.array(ids), **M)

    pos_of = {p["id"]: set(p["positives"]) for p in pairs}
    idx = {p: i for i, p in enumerate(ids)}
    queries = [p["id"] for p in pairs
               if p["id"] in idx and any(b in idx for b in pos_of[p["id"]])][:max_queries]
    print(f"pool {len(ids):,} papers | {len(queries)} usable queries\n")

    texts = {r["paper_id"]: f"{r.get('title') or ''}. {r.get('abstract') or ''}"
             for r in _page(url, key, "papers", "paper_id,title,abstract")}

    def z(a):
        s = a.std()
        return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)

    # Per-query z-normalised leg scores over the FULL pool, computed once.
    per_q = []
    h = {"apikey": key, "Authorization": f"Bearer {key}",
         "Content-Type": "application/json"}
    for n, qid in enumerate(queries):
        i = idx[qid]
        legs = {k: z(M[k] @ M[k][i]) for k in ("p2", "p3", "abstract")}
        lex = np.zeros(len(ids), dtype=np.float32)
        try:
            body = json.dumps({"query_text": texts.get(qid, "")[:2000],
                               "match_count": 3000}).encode()
            req = urllib.request.Request(f"{url}/rest/v1/rpc/match_papers_lexical",
                                         data=body, headers=h)
            for r in json.loads(urllib.request.urlopen(req, timeout=120).read()):
                j = idx.get(r["paper_id"])
                if j is not None:
                    lex[j] = r["similarity"]
        except Exception as exc:                # noqa: BLE001
            print(f"  lexical failed for {qid}: {type(exc).__name__}")
        legs["lexical"] = z(lex)
        gold = np.array([idx[b] for b in pos_of[qid] if b in idx])
        legs["p2"][i] = legs["p3"][i] = legs["abstract"][i] = -9e9
        legs["lexical"][i] = -9e9               # never retrieve the query itself
        per_q.append((legs, gold))
        if (n + 1) % 25 == 0:
            print(f"  scored {n+1}/{len(queries)} queries", flush=True)

    def evaluate(w):
        rec = {10: [], 50: [], 100: []}
        for legs, gold in per_q:
            f = sum(w[k] * legs[k] for k in LEGS if w[k])
            order = np.argsort(-f)
            rank_of = np.empty(len(ids), dtype=np.int64)
            rank_of[order] = np.arange(len(ids))
            g = rank_of[gold]
            for k in rec:
                rec[k].append(float((g < k).sum()) / len(gold))
        return {k: float(np.mean(v)) for k, v in rec.items()}

    results = []
    named = {
        "baseline_0.45/0.55":  dict(p2=.45, p3=.55, abstract=0, lexical=0),
        "p3_only":             dict(p2=0, p3=1, abstract=0, lexical=0),
        "p2_only":             dict(p2=1, p3=0, abstract=0, lexical=0),
        "abstract_only":       dict(p2=0, p3=0, abstract=1, lexical=0),
        "lexical_only":        dict(p2=0, p3=0, abstract=0, lexical=1),
        "multikind_start":     dict(p2=.25, p3=.25, abstract=.30, lexical=.20),
        "equal_4":             {k: 0.25 for k in LEGS},
    }
    for name, w in named.items():
        results.append({"name": name, "weights": w, **{f"recall@{k}": v
                                                       for k, v in evaluate(w).items()}})
        print(f"{name:22s} recall@10={results[-1]['recall@10']:.4f} "
              f"@100={results[-1]['recall@100']:.4f}", flush=True)

    print(f"\nrandom search, {n_random} draws on the simplex")
    rng = np.random.default_rng(20260730)
    best = None
    for t in range(n_random):
        a = rng.dirichlet(np.ones(len(LEGS)))
        w = dict(zip(LEGS, a.tolist()))
        r = evaluate(w)
        results.append({"name": f"rand{t}", "weights": w,
                        **{f"recall@{k}": v for k, v in r.items()}})
        if best is None or r[100] > best[1]:
            best = (w, r[100])
            print(f"  new best @100={r[100]:.4f}  " +
                  " ".join(f"{k}={v:.2f}" for k, v in w.items()), flush=True)

    results.sort(key=lambda r: -r["recall@100"])
    REPORT.write_text(json.dumps({"n_queries": len(queries), "pool": len(ids),
                                  "results": results}, indent=1))
    print(f"\n{'config':22s} {'r@10':>8} {'r@50':>8} {'r@100':>8}")
    for r in results[:12]:
        print(f"{r['name']:22s} {r['recall@10']:>8.4f} {r['recall@50']:>8.4f} "
              f"{r['recall@100']:>8.4f}")
    print(f"\nwrote {REPORT.name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--max-queries", type=int, default=200)
    a = ap.parse_args()
    if a.build:
        build()
    elif a.sweep:
        sweep(a.random, a.max_queries)
    else:
        print("pick --build or --sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
