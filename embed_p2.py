import os
import sys
from supabase import create_client
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

# Model loads once at startup — all embedding calls share it.
# all-MiniLM-L6-v2 runs entirely on local CPU, no API calls.
# Slow first load (~30 seconds), fast thereafter.
print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-large-en-v1.5")
print("Model loaded.\n")

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def fetch_all(table, select, nonnull=None):
    rows = []
    offset = 0
    while True:
        query = supabase.table(table).select(select)
        if nonnull:
            query = query.not_.is_(nonnull, "null")
        batch = query.range(offset, offset + 999).execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return rows

def embed_text(text):
    """
    Encodes a string using the local sentence-transformer model.
    Returns None for empty strings — prevents inserting null
    vectors that would break similarity search.
    """
    if not text or not text.strip():
        return None
    return model.encode(text).tolist()

# --------------------------------------------------
# P2 EMBEDDING
#
# Embeds one field from pass_2 per paper:
# - vector_canonical: the matching vector (canonical_sentence)
#
# vector_canonical is the most important. The canonical_sentence
# is built deterministically in pass2.py from normalized fields,
# so two papers with the same mechanism produce nearly identical
# strings and therefore nearly identical vectors. This is the
# mechanism that makes cross-domain matching work.
#
# Three further vectors used to be written here (mechanism_types,
# causal_summary, constraints). None was ever read by retrieval,
# and all three were dropped in migration 016.
#
# Selecting only needed fields — not * from pass_2.
# pass_2 contains large reasoning fields that aren't used
# for embedding. Fetching * at 2000 papers is unnecessarily
# large and slows the initial fetch.
# --------------------------------------------------

def get_unprocessed_p2():
    """
    Returns pass_2 rows that don't yet have an embeddings entry.
    Resumable — safe to interrupt and restart.
    Also fetches title from papers table for readable output.
    """
    pass2_rows = fetch_all("pass_2", "paper_id, canonical_sentence")
    processed = fetch_all("embeddings", "paper_id", nonnull="vector_canonical")
    processed_ids = {r["paper_id"] for r in processed}
    unprocessed = [r for r in pass2_rows if r["paper_id"] not in processed_ids]

    if not unprocessed:
        return []

    # Fetch titles for readable output — batched to avoid URL limits
    title_map = {}
    batch_size = 100
    ids = [r["paper_id"] for r in unprocessed]
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        batch = supabase.table("papers")\
            .select("paper_id, title")\
            .in_("paper_id", batch_ids)\
            .execute().data
        for r in batch:
            title_map[r["paper_id"]] = r.get("title", "")

    for row in unprocessed:
        row["title"] = title_map.get(row["paper_id"], "")

    return unprocessed

def embed_paper_p2(row):
    """
    Embeds and inserts the P2 canonical vector for a single paper.
    Returns True on success, False on failure.
    """
    try:
        # 2026-08-23: this used to write four vectors. vector_mechanism_types,
        # vector_causal_summary and vector_constraints were dropped in migration
        # 016 -- none carried retrieval weight, and together they were most of a
        # 722 MB table. Writing them now fails with "column does not exist".
        record = {
            "paper_id": row["paper_id"],
            "vector_canonical": embed_text(row.get("canonical_sentence") or ""),
        }
        if record["vector_canonical"] is None:
            return False
        # Preserve existing abstract and canonical embeddings on concurrent backfills.
        supabase.table("embeddings").upsert(record, on_conflict="paper_id", ignore_duplicates=True).execute()
        supabase.table("embeddings").update({"vector_canonical": record["vector_canonical"]}) \
            .eq("paper_id", row["paper_id"]).is_("vector_canonical", "null").execute()
        return True
    except Exception as e:
        print(f"  ✗ Failed: {row['paper_id'][:40]} — {e}")
        return False

def run_p2():
    rows = get_unprocessed_p2()
    print(f"Found {len(rows)} papers to embed (P2)\n")

    ok = 0
    failed_ids = []

    for i, row in enumerate(rows):
        title = row.get("title", row["paper_id"])[:60]
        print(f"[{i+1}/{len(rows)}] {title}")
        success = embed_paper_p2(row)
        if success:
            print(f"  ✓")
            ok += 1
        else:
            failed_ids.append(row["paper_id"])

    print(f"\nP2 embedding complete — {ok} succeeded, {len(failed_ids)} failed")

    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nRe-run embed_p2.py to retry — get_unprocessed_p2 will pick these up.")

    return ok, failed_ids

# --------------------------------------------------
# P3 EMBEDDING
#
# Updates the vector_p3 column in the embeddings table
# for papers that have a pass_3 entry but no vector_p3.
#
# Checks specifically for NULL vector_p3 — not just
# whether an embeddings row exists. The previous version
# returned all pass_3 papers with an embeddings row,
# which on a re-run would re-embed every paper even if
# vector_p3 was already set. At 2000 papers that's 2000
# unnecessary embedding calls.
#
# Uses UPDATE not INSERT — the embeddings row already
# exists from P2 embedding. P3 adds a new vector column
# to an existing row.
# --------------------------------------------------

def get_unembedded_p3():
    """
    Returns pass_3 rows whose embeddings.vector_p3 is NULL, PAGINATED.
    Fixed 2026-07-05: the previous version called the RPC get_null_vector_p3_ids,
    which PostgREST caps at 1000 rows, so a single `embed_p2.py --p3` run silently
    embedded only 1000 papers and left the rest with NULL vector_p3 (the highest-
    weighted retrieval leg). The Supabase client DOES support .is_(col, "null") on
    a vector column, so we page through it with no cap.
    """
    pass3_rows = fetch_all("pass_3", "paper_id, canonical_sentence_p3")
    if not pass3_rows:
        return []
    pass3_map = {r["paper_id"]: r for r in pass3_rows}
    # Page over embeddings rows still missing vector_p3 (no 1000-row cap).
    null_ids = set()
    offset = 0
    while True:
        batch = supabase.table("embeddings")\
            .select("paper_id")\
            .is_("vector_p3", "null")\
            .range(offset, offset + 999)\
            .execute()
        null_ids.update(r["paper_id"] for r in batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    # Only pass_3 papers (which carry canonical_sentence_p3) that still need vector_p3.
    return [pass3_map[pid] for pid in null_ids if pid in pass3_map]


def embed_paper_p3(row):
    """
    Updates vector_p3 for a single paper.
    Uses UPDATE not INSERT — embeddings row already exists from P2.
    Returns True on success, False on failure.
    """
    pid = row["paper_id"]
    try:
        vector = embed_text(row.get("canonical_sentence_p3") or "")
        if vector is None:
            print(f"  ✗ Empty canonical_sentence_p3: {pid[:40]}")
            return False
        supabase.table("embeddings")\
            .update({"vector_p3": vector})\
            .eq("paper_id", pid)\
            .execute()
        return True
    except Exception as e:
        print(f"  ✗ Failed: {pid[:40]} — {e}")
        return False

def run_p3():
    rows = get_unembedded_p3()
    print(f"Found {len(rows)} papers to embed (P3)\n")

    ok = 0
    failed_ids = []

    for i, row in enumerate(rows):
        pid = row["paper_id"]
        print(f"[{i+1}/{len(rows)}] {pid[:40]}")
        success = embed_paper_p3(row)
        if success:
            print(f"  ✓")
            ok += 1
        else:
            failed_ids.append(pid)

    print(f"\nP3 embedding complete — {ok} succeeded, {len(failed_ids)} failed")

    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nRe-run embed_p2.py --p3 to retry.")

    return ok, failed_ids

# --------------------------------------------------
# VALIDATION CHECKS
# --------------------------------------------------

VALIDATION_QUERIES = """
-- Run after embed_p2.py completes to confirm vectors are populated.

-- 1. P2 vector coverage
-- Flag if any paper has a NULL vector_canonical
SELECT COUNT(*) as total,
       COUNT(vector_canonical) as has_canonical,
       COUNT(*) - COUNT(vector_canonical) as missing_canonical
FROM embeddings;

-- 2. P3 vector coverage
-- Flag if any pass_3 paper is missing vector_p3
SELECT COUNT(*) as pass3_total,
       COUNT(e.vector_p3) as has_p3,
       COUNT(*) - COUNT(e.vector_p3) as missing_p3
FROM pass_3 p3
LEFT JOIN embeddings e ON e.paper_id = p3.paper_id;
"""

# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--p3":
        run_p3()
    else:
        run_p2()
        print("\n" + "="*60)
        print("Validation queries:")
        print(VALIDATION_QUERIES)
        print("Next step: run embed_p2.py --p3 after pass3.py completes")