"""Backfills embeddings.vector_abstract — the raw abstract, as written.

WHY THIS EXISTS
---------------
Measured 2026-07-29 on this corpus: 11,434 papers, 716 query papers, 4,055
same-field and 1,150 cross-field citation positives. Ground truth is OpenAlex
`referenced_works` + `primary_topic.field` — researchers' own citation
decisions, no LLM judge anywhere. recall@100:

                 same-field   cross-field
  abstract          0.6378       0.2629
  canonical         0.2771       0.1484
  canonical_p3      0.0404       0.0426

Every paired Wilcoxon p=1.0. The raw abstract wins on BOTH arms — including
cross-field, which is the arm the canonical collapse exists to serve.

`papers.abstract` is populated for 13,332 of 13,529 papers and has never been
embedded. This adds the column's contents. It changes no existing vector and no
RPC, so retrieval behaviour is unchanged until something reads `vector_abstract`.

See docs/decisions/RESULTS_crossfield_representation_2026-07-29.md.

RESUMABLE, AND PAGINATED PAST THE 1000-ROW CAP. embed_p2.py records that a
previous `--p3` run silently embedded only 1000 papers because PostgREST caps
responses at 1000 rows, leaving the highest-weighted retrieval leg mostly NULL.
The same trap applies to any `.is_(col, "null")` scan, so this pages explicitly
and re-checks its own coverage at the end rather than trusting a single query.

Usage:
    venv/bin/python embed_abstract.py            # backfill everything missing
    venv/bin/python embed_abstract.py --limit 50 # smoke test
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

# BGE-large: 1024 dimensions, matching vector_canonical and vector_p3. Using a
# different model here would silently produce vectors that cannot be compared
# against the existing columns.
MODEL_NAME = "BAAI/bge-large-en-v1.5"
MIN_ABSTRACT_CHARS = 100
BATCH = 32

print(f"Loading {MODEL_NAME} ...")
model = SentenceTransformer(MODEL_NAME)
print("Model loaded.\n")


def fetch_all(table, select, **eq):
    """Page through a table with no 1000-row cap."""
    rows, offset = [], 0
    while True:
        q = supabase.table(table).select(select)
        for key, value in eq.items():
            q = q.eq(key, value)
        batch = q.range(offset, offset + 999).execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            return rows
        offset += 1000


def missing_vector_abstract():
    """paper_ids whose embeddings row exists but vector_abstract is NULL."""
    null_ids, offset = set(), 0
    while True:
        batch = (supabase.table("embeddings")
                 .select("paper_id")
                 .is_("vector_abstract", "null")
                 .range(offset, offset + 999).execute())
        null_ids.update(r["paper_id"] for r in batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return null_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    papers = fetch_all("papers", "paper_id, abstract")
    abstracts = {
        r["paper_id"]: " ".join((r.get("abstract") or "").split())
        for r in papers
        if r.get("abstract") and len(" ".join(r["abstract"].split())) >= MIN_ABSTRACT_CHARS
    }
    print(f"{len(papers):,} papers, {len(abstracts):,} with a usable abstract")

    todo = sorted(missing_vector_abstract() & abstracts.keys())
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo):,} to embed\n")
    if not todo:
        print("Nothing to do.")
        return

    ok, failed = 0, []
    for i in range(0, len(todo), BATCH):
        chunk = todo[i : i + BATCH]
        try:
            vectors = model.encode([abstracts[p] for p in chunk],
                                    normalize_embeddings=True).tolist()
            # One upsert per BATCH, not per paper. Per-paper UPDATEs meant 32
            # round trips per encoded batch, which dominated wall time and left
            # the process idle in uninterruptible sleep -- measured 110
            # papers/min falling to 53 as memory pressure built.
            supabase.table("embeddings").upsert(
                [{"paper_id": pid, "vector_abstract": vec}
                 for pid, vec in zip(chunk, vectors)],
                on_conflict="paper_id").execute()
            ok += len(chunk)
        except Exception as exc:  # noqa: BLE001
            failed.extend(chunk)
            print(f"  ✗ batch at {i}: {type(exc).__name__} — {exc}")
        done = min(i + BATCH, len(todo))
        print(f"[{done}/{len(todo)}] {done / len(todo) * 100:.0f}%", flush=True)

    print(f"\nEmbedded {ok:,}, failed {len(failed):,}")

    # Verify coverage independently rather than trusting the loop counter --
    # this is exactly the check whose absence let the vector_p3 backfill report
    # success while most rows stayed NULL.
    remaining = missing_vector_abstract() & abstracts.keys()
    print(f"Still missing vector_abstract: {len(remaining):,}")
    if remaining:
        print("Re-run to retry — the scan is resumable.")


if __name__ == "__main__":
    sys.exit(main())
