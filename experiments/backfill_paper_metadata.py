#!/usr/bin/env python3
"""
backfill_paper_metadata.py — §8/§11/§12: journal / author / open-access backfill.

Pulls venue, author, and open-access metadata for every paper already in the
corpus from OpenAlex (the same source ingest.py uses) and writes it into the new
papers columns from migration 013. Metadata only — no content re-ingestion, no
re-embedding.

  * works endpoint    -> journal, publisher, venue_type, source id, open_access, authors
  * sources endpoint  -> venue_citedness (2yr mean citedness) for each unique venue

Resumable (only fetches rows where journal IS NULL) and checkpointed to a JSON in
data/runs/. Dry-run by default; pass --apply to write to the DB.

Usage:
    venv/bin/python experiments/backfill_paper_metadata.py            # dry-run, small
    venv/bin/python experiments/backfill_paper_metadata.py --limit 100 --apply
    venv/bin/python experiments/backfill_paper_metadata.py --all --apply
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

MAILTO = OPENALEX_MAILTO
CKPT = ROOT / "data/runs/paper_metadata_backfill_2026-07-10.json"

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))


def _get(url: str) -> dict:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))   # backoff on transient/429


def _short(oid: str) -> str:
    return (oid or "").rstrip("/").split("/")[-1]


def fetch_ids_needing_backfill(limit: int | None) -> list:
    ids, offset, page = [], 0, 1000
    while True:
        # is_oa is set for every paper (even venue-less preprints), so it's the
        # reliable "not yet backfilled" signal — journal stays NULL for preprints.
        q = (supabase.table("papers").select("paper_id")
             .is_("is_oa", "null").order("paper_id")
             .range(offset, offset + page - 1).execute().data)
        ids.extend(r["paper_id"] for r in q)
        if len(q) < page or (limit and len(ids) >= limit):
            break
        offset += page
    return ids[:limit] if limit else ids


def fetch_works(ids: list) -> dict:
    """paper_id -> metadata dict (venue_citedness filled in a later pass)."""
    out = {}
    sel = "id,display_name,authorships,primary_location,open_access"
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        url = (f"https://api.openalex.org/works?filter=ids.openalex:{'|'.join(batch)}"
               f"&select={sel}&per-page=50&mailto={MAILTO}")
        data = _get(url)
        for w in data.get("results", []):
            pid = _short(w["id"])
            src = (w.get("primary_location") or {}).get("source") or {}
            oa = w.get("open_access") or {}
            out[pid] = {
                "journal": src.get("display_name"),
                "publisher": src.get("host_organization_name"),
                "venue_type": src.get("type"),
                "source_id": _short(src.get("id")) if src.get("id") else None,
                "is_oa": oa.get("is_oa"),
                "oa_status": oa.get("oa_status"),
                "oa_url": oa.get("oa_url"),
                "authors": [a["author"]["display_name"]
                            for a in (w.get("authorships") or []) if a.get("author")],
                "venue_citedness": None,
            }
        if (i // 50) % 20 == 0:
            print(f"  works {i + len(batch)}/{len(ids)}")
        time.sleep(0.11)                       # polite pool ~10 req/s
    return out


def fetch_venue_citedness(meta: dict) -> None:
    src_ids = sorted({m["source_id"] for m in meta.values() if m.get("source_id")})
    print(f"  {len(src_ids)} unique venues -> citedness")
    cited = {}
    for i in range(0, len(src_ids), 50):
        batch = src_ids[i:i + 50]
        url = (f"https://api.openalex.org/sources?filter=ids.openalex:{'|'.join(batch)}"
               f"&select=id,summary_stats&per-page=50&mailto={MAILTO}")
        for s in _get(url).get("results", []):
            cited[_short(s["id"])] = (s.get("summary_stats") or {}).get("2yr_mean_citedness")
        time.sleep(0.11)
    for m in meta.values():
        if m.get("source_id"):
            m["venue_citedness"] = cited.get(m["source_id"])


def apply_updates(meta: dict) -> int:
    def _update(item):
        pid, m = item
        payload = {k: m[k] for k in
                   ("journal", "publisher", "venue_type", "venue_citedness",
                    "is_oa", "oa_status", "oa_url", "authors")}
        try:
            supabase.table("papers").update(payload).eq("paper_id", pid).execute()
            return True
        except Exception as e:
            print(f"  ! update {pid} failed: {e}")
            return False
    ok = 0
    with ThreadPoolExecutor(max_workers=8) as ex:   # 8 avoids local-socket EAGAIN
        for r in ex.map(_update, meta.items()):
            ok += 1 if r else 0
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--all", action="store_true", help="ignore --limit, do every remaining paper")
    ap.add_argument("--apply", action="store_true", help="write to the DB (default: dry-run)")
    args = ap.parse_args()

    limit = None if args.all else args.limit
    t0 = time.time()
    ids = fetch_ids_needing_backfill(limit)
    print(f"{len(ids)} papers need metadata backfill")
    if not ids:
        return
    meta = fetch_works(ids)
    fetch_venue_citedness(meta)

    got_journal = sum(1 for m in meta.values() if m.get("journal"))
    got_authors = sum(1 for m in meta.values() if m.get("authors"))
    got_oa = sum(1 for m in meta.values() if m.get("is_oa") is not None)
    print(f"fetched {len(meta)}: journal={got_journal} authors={got_authors} oa={got_oa}")
    json.dump(meta, open(CKPT, "w"), indent=2)
    print(f"checkpoint -> {CKPT}")

    if args.apply:
        ok = apply_updates(meta)
        print(f"applied {ok}/{len(meta)} DB updates")
    else:
        print("dry-run (no DB writes) — pass --apply to persist")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
