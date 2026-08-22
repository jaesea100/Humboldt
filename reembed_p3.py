"""Re-embeds vector_p3 IN PLACE after the canonical_sentence_p3 fix.

WHY IN PLACE, NOT NULL-THEN-FILL
--------------------------------
match_papers_p3 contains `WHERE e.vector_p3 IS NOT NULL`. Nulling the column to
mark work — the pattern embed_p2.py uses — would silently remove those papers
from every search result, with no error, for as long as re-embedding takes. On
this host that has meant hours. So progress is tracked in a local file and each
vector is overwritten directly. The column is never empty; during the run it
holds a mix of old and new vectors, which degrades gracefully instead of
breaking.

WHY IT NEEDS REDOING
--------------------
canonical_sentence_p3 was a category label, not a document: 208 distinct values
across 11,434 papers, one string covering 2,246 of them, measured at recall@100
= 0.0404 (near chance) while being the highest-weighted leg in match_papers_p3.
pass3.py now appends pass_2.causal_summary, and the existing rows were backfilled
the same way — 208 -> 11,463 distinct, 1.8% -> 100% unique.

These vectors were built from the OLD text and no longer correspond to the
sentences they came from. Until this runs, retrieval behaviour is exactly what
it was; the fix only lands here.

See docs/decisions/RESULTS_crossfield_representation_2026-07-29.md

Usage:
    venv/bin/python reembed_p3.py --limit 1500    # one bounded chunk
    venv/bin/python reembed_p3.py                 # everything remaining
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

MODEL_NAME = "BAAI/bge-large-en-v1.5"   # 1024-dim, matching the column
STATE = Path(__file__).parent / ".reembed_p3_done.json"
BATCH = 32

print(f"Loading {MODEL_NAME} ...")
model = SentenceTransformer(MODEL_NAME)
print("Model loaded.\n")


def fetch_all(table, select):
    rows, offset = [], 0
    while True:
        batch = supabase.table(table).select(select).range(offset, offset + 999).execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            return rows
        offset += 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="0 = all remaining")
    args = ap.parse_args()

    sentences = {
        r["paper_id"]: " ".join((r.get("canonical_sentence_p3") or "").split())
        for r in fetch_all("pass_3", "paper_id, canonical_sentence_p3")
        if r.get("canonical_sentence_p3")
    }
    done = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    todo = sorted(set(sentences) - done)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(sentences):,} pass_3 sentences | {len(done):,} already re-embedded | "
          f"{len(todo):,} this run\n")
    if not todo:
        print("Nothing to do.")
        return

    ok, failed = 0, []
    for i in range(0, len(todo), BATCH):
        chunk = todo[i : i + BATCH]
        try:
            vectors = model.encode([sentences[p] for p in chunk],
                                   normalize_embeddings=True).tolist()
            # UPDATE, not upsert-with-null: the row already exists and every
            # other vector column on it must be left untouched.
            for pid, vec in zip(chunk, vectors):
                supabase.table("embeddings").update(
                    {"vector_p3": vec}).eq("paper_id", pid).execute()
            ok += len(chunk)
            done.update(chunk)
            STATE.write_text(json.dumps(sorted(done)))   # checkpoint every batch
        except Exception as exc:  # noqa: BLE001
            failed.extend(chunk)
            print(f"  ✗ batch at {i}: {type(exc).__name__} — {exc}")
        d = min(i + BATCH, len(todo))
        print(f"[{d}/{len(todo)}] {d / len(todo) * 100:.0f}%", flush=True)

    print(f"\nRe-embedded {ok:,}, failed {len(failed):,}")
    print(f"Total done: {len(done):,} / {len(sentences):,}")
    if len(done) < len(sentences):
        print("Re-run to continue — progress is checkpointed per batch.")


if __name__ == "__main__":
    sys.exit(main())
