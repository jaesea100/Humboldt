"""Backfills the *_specter2 vector columns added in migration 006.

Resumable — only processes rows where the specter2 column is still NULL,
same pattern as embed_p2.py's get_unprocessed_p2 / embed_p3.py's
get_unembedded_p3. Safe to interrupt and re-run.

Usage:
    venv/bin/python embed_specter2_backfill.py            # all three columns
    venv/bin/python embed_specter2_backfill.py --field canonical
    venv/bin/python embed_specter2_backfill.py --field p3
    venv/bin/python embed_specter2_backfill.py --field causal
"""
import os
import sys
import time
from supabase import create_client
from dotenv import load_dotenv

import embed_specter2_model

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))


def with_retry(fn, attempts=3, base_delay=2):
    """
    Calls fn() with retry-with-backoff on transient network errors.
    3 attempts, short exponential backoff (2s, 4s).

    Catches broad Exception rather than a narrow list — matches
    embed_p2.py's existing per-row try/except convention. Production
    evidence for why this exists: httpx.RemoteProtocolError (an HTTP/2
    stream reset from the postgrest client) fired twice in one ~2-hour
    run against this exact corpus, once inside fetch_all's .execute()
    and once inside a per-row .update().execute().
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(base_delay * (2 ** (attempt - 1)))


def fetch_all(table, select):
    rows = []
    offset = 0
    while True:
        batch = with_retry(
            lambda: supabase.table(table).select(select).range(offset, offset + 999).execute()
        )
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return rows


def _update_vector(column, pid, vec):
    with_retry(
        lambda: supabase.table("embeddings").update({column: vec}).eq("paper_id", pid).execute()
    )


def backfill_canonical():
    pass2 = {r["paper_id"]: r["canonical_sentence"] for r in fetch_all("pass_2", "paper_id, canonical_sentence")}
    rows = fetch_all("embeddings", "paper_id, vector_canonical_specter2")
    todo = [r["paper_id"] for r in rows if r["vector_canonical_specter2"] is None and pass2.get(r["paper_id"])]
    print(f"canonical: {len(todo)} rows to backfill")
    ok = 0
    failed_ids = []
    for i, pid in enumerate(todo):
        try:
            vec = embed_specter2_model.embed([pass2[pid]])[0]
            _update_vector("vector_canonical_specter2", pid, vec)
            ok += 1
        except Exception as e:
            print(f"  ✗ Failed: {pid[:40]} — {e}")
            failed_ids.append(pid)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)}")
    print(f"canonical done: {ok}")
    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nSafe to re-run this script to retry — only NULL rows are reprocessed.")


def backfill_p3():
    pass3 = {r["paper_id"]: r["canonical_sentence_p3"] for r in fetch_all("pass_3", "paper_id, canonical_sentence_p3")}
    rows = fetch_all("embeddings", "paper_id, vector_p3_specter2")
    todo = [r["paper_id"] for r in rows if r["vector_p3_specter2"] is None and pass3.get(r["paper_id"])]
    print(f"p3: {len(todo)} rows to backfill")
    ok = 0
    failed_ids = []
    for i, pid in enumerate(todo):
        try:
            vec = embed_specter2_model.embed([pass3[pid]])[0]
            _update_vector("vector_p3_specter2", pid, vec)
            ok += 1
        except Exception as e:
            print(f"  ✗ Failed: {pid[:40]} — {e}")
            failed_ids.append(pid)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)}")
    print(f"p3 done: {ok}")
    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nSafe to re-run this script to retry — only NULL rows are reprocessed.")


def backfill_causal():
    # causal_summary lives in pass_2 (not pass_1 — pass_1 has no causal_summary
    # column; verified against pass_2 schema and embed_p2.py's get_unprocessed_p2,
    # which reads causal_summary from pass_2 and writes vector_causal_summary).
    pass2 = {r["paper_id"]: r["causal_summary"] for r in fetch_all("pass_2", "paper_id, causal_summary")}
    rows = fetch_all("embeddings", "paper_id, vector_causal_summary_specter2")
    todo = [r["paper_id"] for r in rows if r["vector_causal_summary_specter2"] is None and pass2.get(r["paper_id"])]
    print(f"causal: {len(todo)} rows to backfill")
    ok = 0
    failed_ids = []
    for i, pid in enumerate(todo):
        try:
            vec = embed_specter2_model.embed([pass2[pid]])[0]
            _update_vector("vector_causal_summary_specter2", pid, vec)
            ok += 1
        except Exception as e:
            print(f"  ✗ Failed: {pid[:40]} — {e}")
            failed_ids.append(pid)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)}")
    print(f"causal done: {ok}")
    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nSafe to re-run this script to retry — only NULL rows are reprocessed.")


if __name__ == "__main__":
    field = None
    if len(sys.argv) > 2 and sys.argv[1] == "--field":
        field = sys.argv[2]
    if field in (None, "canonical"):
        backfill_canonical()
    if field in (None, "p3"):
        backfill_p3()
    if field in (None, "causal"):
        backfill_causal()
