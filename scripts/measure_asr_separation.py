"""
measure_asr_separation.py — the FREE gate before any 🔴 spend.
See archive/OPTIMIZATION_PLAN.md §3.2.5 and §5 step 11.

Question it answers: did the domain-keyed Pass-3 rewrite (pass3_rephrase + re-embed)
actually make adaptive_structural_response (ASR) papers separate by domain group
in vector_p3 space? If yes, the cheap phrase-only fix worked and you can SKIP the
expensive --reclassify-ids step. If no, you have evidence the gap is real.

Run it BEFORE the rephrase (baseline) and AFTER (to compare). 🟢 local, no API $.
Needs numpy (pip install numpy).

It reports, over ASR papers:
  - mean intra-group cosine (within structural; within biological)
  - mean inter-group cosine (structural vs biological)
  - separation = intra − inter  (higher = better separation)
A successful fix RAISES intra-group similarity and LOWERS inter-group similarity,
so `separation` should increase after the rewrite.

Usage:
    python measure_asr_separation.py                # uses vector_p3
    python measure_asr_separation.py --label before # tag the printout
"""

import os
import sys
import json
from supabase import create_client
from dotenv import load_dotenv

try:
    import numpy as np
except ImportError:
    print("ERROR: pip install numpy"); sys.exit(1)

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

STRUCTURAL = {"geophysics", "materials_science", "mechanical_engineering"}
BIOLOGICAL = {"neuroscience", "psycholinguistics", "immunology", "ecology"}
FAMILY = "adaptive_structural_response"


def _parse_vec(v):
    if v is None:
        return None
    if isinstance(v, list):
        return np.asarray(v, dtype=np.float32)
    if isinstance(v, str):
        try:
            return np.asarray(json.loads(v), dtype=np.float32)
        except Exception:
            return None
    return None


def _paginate_ids(eq):
    """Paginated — PostgREST caps a single .execute() at 1000 rows."""
    rows, off = [], 0
    while True:
        batch = (supabase.table("pass_3").select("paper_id")
                 .eq(eq[0], eq[1]).range(off, off + 999).execute().data)
        rows.extend(batch)
        if len(batch) < 1000:
            break
        off += 1000
    return [r["paper_id"] for r in rows]


def fetch_asr_vectors():
    # ids in the ASR family (paginated so it can't truncate if ASR grows >1000)
    ids = _paginate_ids(("mechanism_family", FAMILY))
    if not ids:
        print(f"No papers in family {FAMILY}."); sys.exit(0)
    # domains
    dom = {}
    for i in range(0, len(ids), 100):
        for r in supabase.table("papers").select("paper_id, domain").in_("paper_id", ids[i:i+100]).execute().data:
            dom[r["paper_id"]] = r.get("domain", "unknown")
    # vectors
    vecs = {}
    for i in range(0, len(ids), 100):
        for r in supabase.table("embeddings").select("paper_id, vector_p3").in_("paper_id", ids[i:i+100]).execute().data:
            v = _parse_vec(r.get("vector_p3"))
            if v is not None:
                vecs[r["paper_id"]] = v
    struct, bio = [], []
    for pid, v in vecs.items():
        d = dom.get(pid, "unknown")
        n = np.linalg.norm(v)
        if n == 0:
            continue
        v = v / n
        if d in STRUCTURAL:
            struct.append(v)
        elif d in BIOLOGICAL:
            bio.append(v)
    return np.array(struct), np.array(bio)


def mean_pairwise(a, b=None):
    """Mean cosine between rows of a and rows of b (or within a if b is None).
    Vectors are pre-normalized, so cosine = dot product."""
    if b is None:
        if len(a) < 2:
            return float("nan")
        sims = a @ a.T
        iu = np.triu_indices(len(a), k=1)
        return float(sims[iu].mean())
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float((a @ b.T).mean())


if __name__ == "__main__":
    label = ""
    if "--label" in sys.argv:
        label = sys.argv[sys.argv.index("--label") + 1]

    struct, bio = fetch_asr_vectors()
    intra_struct = mean_pairwise(struct)
    intra_bio = mean_pairwise(bio)
    inter = mean_pairwise(struct, bio)
    intra = np.nanmean([intra_struct, intra_bio])
    separation = intra - inter

    tag = f" [{label}]" if label else ""
    print(f"\nASR vector_p3 separation{tag}")
    print(f"  structural papers: {len(struct)}   biological papers: {len(bio)}")
    print(f"  intra-group cosine  : structural={intra_struct:.4f}  biological={intra_bio:.4f}  mean={intra:.4f}")
    print(f"  inter-group cosine  : {inter:.4f}")
    print(f"  SEPARATION (intra-inter): {separation:.4f}   (higher is better)")
    print("\nInterpretation: run before and after the rephrase+re-embed. If SEPARATION")
    print("rises, the 🟢 phrase fix worked — you can skip the 🔴 --reclassify step.")
