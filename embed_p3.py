"""
embed_p3.py — id-scoped re-embedding (supersedes embed_p2.py for targeted refresh).
See archive/OPTIMIZATION_PLAN.md §3.5.1.

After pass3_rephrase.py --rephrase-* changes canonical_sentence_p3 for a set of papers
(e.g. the ~750 ASR papers), ONLY their vector_p3 needs recomputing. embed_p2.py
re-scans the whole table; this re-embeds exactly the ids you pass. 🟡 local CPU,
no API $. P2 vectors are untouched.

Usage:
    python embed_p3.py --ids <id1> <id2> ...     # re-embed vector_p3 for these ids
    python embed_p3.py --family adaptive_structural_response   # all ids in a family
    python embed_p3.py --null-only               # re-embed every paper whose vector_p3 is NULL
"""

import os
import sys
from supabase import create_client
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

print("Loading embedding model (BAAI/bge-large-en-v1.5)...")
model = SentenceTransformer("BAAI/bge-large-en-v1.5")
print("Model loaded.\n")


def embed_text(text):
    if not text or not text.strip():
        return None
    return model.encode(text).tolist()


def _paginate(table, select, eq=None, is_null=None):
    """Paginated fetch — PostgREST caps a single .execute() at 1000 rows, so any
    'fetch all matching' query MUST page with .range() or it silently truncates.
    This was the cause of the incomplete re-embed (ids_null_p3 saw only the first
    1000 pass_3 rows)."""
    rows, off = [], 0
    while True:
        q = supabase.table(table).select(select)
        if eq:
            q = q.eq(eq[0], eq[1])
        if is_null:
            q = q.is_(is_null, "null")
        batch = q.range(off, off + 999).execute().data
        rows.extend(batch)
        if len(batch) < 1000:
            break
        off += 1000
    return rows


def _fetch_p3_sentences(ids):
    rows = []
    for i in range(0, len(ids), 100):
        rows.extend(
            supabase.table("pass_3").select("paper_id, canonical_sentence_p3")
            .in_("paper_id", ids[i:i + 100]).execute().data
        )
    return rows


def reembed_p3(ids):
    rows = _fetch_p3_sentences(ids)
    found = {r["paper_id"] for r in rows}
    missing = [pid for pid in ids if pid not in found]
    if missing:
        print(f"⚠ {len(missing)} id(s) have no pass_3 row, skipped: {missing[:5]}"
              f"{' ...' if len(missing) > 5 else ''}")
    ok, failed = 0, []
    for i, r in enumerate(rows):
        pid = r["paper_id"]
        vec = embed_text(r.get("canonical_sentence_p3") or "")
        if vec is None:
            print(f"  ✗ empty canonical_sentence_p3: {pid[:40]}"); failed.append(pid); continue
        try:
            supabase.table("embeddings").update({"vector_p3": vec}).eq("paper_id", pid).execute()
            ok += 1
            print(f"[{i+1}/{len(rows)}] ✓ {pid[:40]}")
        except Exception as e:
            print(f"  ✗ {pid[:40]} — {e}"); failed.append(pid)
    print(f"\nDone — {ok} re-embedded, {len(failed)} failed, {len(missing)} missing.")
    return ok, failed


def ids_for_family(family):
    # paginated — families like cascading_amplification / threshold_driven_failure
    # exceed 1000 papers and were being truncated by a single .execute().
    return [r["paper_id"] for r in _paginate("pass_3", "paper_id", eq=("mechanism_family", family))]


def ids_null_p3():
    """All papers whose embeddings.vector_p3 IS NULL — queried directly with a
    server-side null filter and PAGINATED, so it is not capped at 1000.
    (reembed_p3 skips any that lack a pass_3 canonical_sentence_p3.)"""
    return [r["paper_id"] for r in _paginate("embeddings", "paper_id", is_null="vector_p3")]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "--ids":
        reembed_p3(sys.argv[2:])
    elif cmd == "--family" and len(sys.argv) > 2:
        reembed_p3(ids_for_family(sys.argv[2]))
    elif cmd == "--null-only":
        reembed_p3(ids_null_p3())
    else:
        print(__doc__)
    sys.exit(0)
