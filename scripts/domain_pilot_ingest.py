"""
domain_pilot_ingest.py — fetch-only pilot for the OpenAlex Topics/subfield domain redesign.

Executes PLAN_domain_pilot_ingest_2026-07-04.md §3 (v1) and PLAN_full_reingest_domain_config_
2026-07-04.md §4 (v2: primary_topic.subfield.id tightening, materials/geophysics claim-order +
discriminating prompt, epidemiology/social_dynamics exclude backstop). De-risking step before
the full re-pull: fetches + relevance-filters a small pilot (~N per domain) across all 11
redesigned domains under NEW topic/subfield filters and writes results to a LOCAL FILE ONLY.

HARD INVARIANT (plan §3, §6): the production `papers` table is NEVER written to by this script.
There is no code path here that calls ingest.insert_papers() or any Supabase write. The only
Supabase access is a READ of existing paper_ids (for the overlap/churn analysis in §4b).

It deliberately REUSES ingest.py's already-hardened, already-committed cheap-filter and
LLM-relevance-filter logic (import, don't copy) so the pilot is a faithful preview of what the
production fetch loop would accept — differing only in (a) the OpenAlex filter key
(primary_topic.subfield.id / primary_topic.id instead of concepts.id) and (b) the no-write
output path.

Output: data/runs/archive/domain_pilot_2026-07-04.json
Usage:  python scripts/domain_pilot_ingest.py [--per-domain 9] [--out PATH] [--domains a,b]
"""
import argparse
import json
import os
import sys
import time

import requests
from dotenv import load_dotenv

# Reuse the production fetch/filter primitives verbatim — the whole point of the pilot is to
# preview the real loop's behavior, so we import its functions rather than reimplement them.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ingest  # noqa: E402  (path insert must precede import)

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")
# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

MAILTO = OPENALEX_MAILTO

# --------------------------------------------------------------------------------------------
# §2 VALIDATED DOMAIN MAP — OpenAlex Topics/subfield boundaries for all 11 redesigned domains.
#
# Chosen by browsing OpenAlex's REAL subfield (252) + topic (~4,500) taxonomy on 2026-07-04 and
# confirming, via works group_by, where each domain's MECHANISM content actually classifies —
# not by assuming the eponymous subfield is the right home. Key findings that shaped this map:
#   - The confused materials/mechanical cluster is one taxonomy node, "Mechanics of Materials"
#     (subfield 2211). Per plan §2 option (b) it is given to ONE domain (materials_science) as its
#     sole authoritative home; mechanical_engineering is narrowed to "Mechanical Engineering"
#     (2210, machines/devices/dynamics). Rock-fracture papers straddle 2211 and Geophysics (1908),
#     exactly the overlap §2 predicted — the relevance filter separates rock vs engineered material.
#   - Several mechanism-narrow domains do NOT map to their eponymous subfield: epidemic
#     transmission-dynamics classify to modeling/theory topics (T10482 Math&Theoretical
#     Epidemiology, T10410 COVID modeling), NOT the clinical "Epidemiology" subfield (2713);
#     chemistry reaction-dynamics (BZ / reaction-diffusion) land in T11187 "Nonlinear Dynamics and
#     Pattern Formation"; collective behavior in opinion-dynamics/network/diffusion topics. For
#     those, primary_topic.id is used instead of a whole subfield (which would be far too coarse).
#
# v2 (2026-07-04) — per PLAN_full_reingest_domain_config_2026-07-04.md, addressing three issues
# the v1 pilot flagged:
#   1. filter_key tightened from `topics.subfield.id` (matches ANY of a paper's topics) to
#      `primary_topic.subfield.id` (matches only its DOMINANT topic) for the 6 subfield-based
#      domains — this is why mechanical_engineering showed 0/9 primary-topic-aligned in v1: papers
#      were pulled in on a secondary/tertiary topic match, not their actual primary classification.
#   2. materials_science gets its own discriminating relevance_prompt ("materials", see
#      ingest.MATERIALS_RELEVANCE_PROMPT) plus reciprocal exclude_keywords rejecting natural
#      geological material — the missing symmetric check that let "Modeling of rock friction"
#      double-accept into both materials_science and geophysics in v1. `claim_priority` makes
#      geophysics (the more restrictive prompt) run first in a shared run so it claims the
#      ambiguous paper; materials_science excludes anything geophysics already claimed.
#   3. epidemiology <-> social_dynamics get reciprocal exclude_keywords: the v1 pilot found
#      "Epidemic Spreading in Scale-Free Networks" misrouted to social_dynamics because that
#      domain's topic ids include network-diffusion methodology shared with epidemiology.
#
# `filter_key` is the OpenAlex works filter field; `filter_ids` are OR-joined into it. Config is
# now fully self-contained (NOT derived from ingest.DOMAINS, which still holds the legacy
# concept_ids-based production config) so this map is a complete, standalone preview of the final
# redesign. NOTE: relevance_prompt values below intentionally KEEP each domain's existing
# discriminating prompt from ingest.py (IMMUNOLOGY_RELEVANCE_PROMPT, ECOLOGY_RELEVANCE_PROMPT,
# etc.) rather than the generic "standard" prompt PLAN_full_reingest_domain_config_2026-07-04.md's
# §2 code block listed for those 8 domains — that plan's own rationale (§1) only justifies the
# three changes above, never argues for dropping those already-tuned prompts, and doing so without
# a stated reason would be a silent quality regression. Flagged for Jackson to confirm or override;
# not applied here.
DOMAIN_MAP = {
    "immunology": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2403"],
        "exclude_keywords": ["clinical trial", "case report", "patient cohort"],
        "relevance_prompt": "immunology", "target_count": 900,
    },
    "neuroscience": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2804"],
        "exclude_keywords": ["clinical trial", "case report", "questionnaire survey"],
        "relevance_prompt": "neuroscience", "target_count": 900,
    },
    "ecology": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2303"],
        "exclude_keywords": ["agricultural yield", "crop management", "livestock"],
        "relevance_prompt": "ecology", "require_ecology_filter": True, "target_count": 900,
    },
    "geophysics": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["1908"],
        "exclude_keywords": [
            "geochemical", "isotope", "mineral", "magma", "volcano",
            "hydrothermal", "geochemistry", "petrology", "crystallography",
            "petroleum", "reservoir", "oil", "gas", "hydraulic fracturing",
            "fracking", "wellbore", "borehole", "drilling",
            "seismic survey", "seismic exploration", "seismic reflection",
            "seismic wave", "earthquake prediction", "tectonic",
            "soil", "clay", "sand", "consolidation", "liquefaction",
        ],
        "relevance_prompt": "geophysics", "target_count": 900,
        "claim_priority": 1,  # runs before materials_science — plan §1.2
    },
    "mechanical_engineering": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2210"],
        "exclude_keywords": [
            "clinical", "patient", "medical", "therapeutic",
            "genome", "gene", "protein", "biological cell",
            "pharmacology", "drug delivery",
        ],
        "relevance_prompt": "mechanical", "target_count": 900,
    },
    "materials_science": {
        "filter_key": "primary_topic.subfield.id", "filter_ids": ["2211"],
        "exclude_keywords": [
            "clinical", "patient", "medical", "therapeutic",
            "genome", "gene", "protein", "biological cell",
            "pharmacology", "drug delivery",
            "geochemical", "mineral", "magma", "volcano", "petrology",
            "in-situ rock", "natural rock", "field outcrop",
        ],
        "relevance_prompt": "materials", "target_count": 900,
        "claim_priority": 2,  # runs after geophysics — plan §1.2
    },
    "psycholinguistics": {
        "filter_key": "primary_topic.id", "filter_ids": ["T10465", "T11587"],
        "exclude_keywords": [], "relevance_prompt": "psycholinguistics", "target_count": 900,
    },
    "epidemiology": {
        "filter_key": "primary_topic.id", "filter_ids": ["T10482", "T10410"],
        "exclude_keywords": ["opinion dynamics", "social contagion", "information cascade"],
        "relevance_prompt": "epidemiology", "target_count": 900,
    },
    "economics_finance": {
        "filter_key": "primary_topic.id", "filter_ids": ["T10127", "T10282"],
        "exclude_keywords": [], "relevance_prompt": "economics", "target_count": 900,
    },
    "social_dynamics": {
        "filter_key": "primary_topic.id", "filter_ids": ["T12592", "T10064", "T12659"],
        "exclude_keywords": [
            "disease", "epidemic", "pathogen", "infection", "outbreak",
            "R0", "basic reproduction number",
        ],
        "relevance_prompt": "social", "target_count": 900,
    },
    "chemistry": {
        "filter_key": "primary_topic.id", "filter_ids": ["T11187", "T13253"],
        "exclude_keywords": [], "relevance_prompt": "chemistry", "target_count": 900,
    },
}


def fetch_pilot(domain, mapping, per_domain, existing_ids, claimed_ids=None):
    """Fetch + filter one domain's pilot slice. NO DB write. Returns list of candidate dicts.

    Mirrors ingest.fetch_papers()'s per-page pipeline (cheap filters -> LLM relevance) but:
      - filters OpenAlex by primary_topic.subfield.id / primary_topic.id instead of concepts.id,
      - records every examined candidate's disposition + its OpenAlex topic hierarchy for §4,
      - stops after `per_domain` acceptances (or a candidate ceiling), and writes nothing.

    `claimed_ids`: paper_ids already ACCEPTED by an earlier domain in this same run (per
    `claim_priority` ordering in main()) — skipped here so an ambiguous paper (e.g. a rock-
    friction paper matching both geophysics and materials_science) is claimed by whichever
    domain's `claim_priority` runs first, not double-accepted into both (plan §1.2).
    """
    exclude_keywords = mapping.get("exclude_keywords", [])
    include_keywords = mapping.get("include_keywords", [])
    require_include = mapping.get("require_include", False)
    require_ecology_filter = mapping.get("require_ecology_filter", False)
    relevance_prompt = mapping.get("relevance_prompt", "standard")
    claimed_ids = claimed_ids or set()

    filter_val = "|".join(mapping["filter_ids"])
    # Ask OpenAlex for the topic hierarchy so §4a can cross-check assigned-domain vs ground truth,
    # and cap candidates examined so a low-yield domain reports instead of grinding for hours.
    select = "id,title,abstract_inverted_index,doi,publication_year,primary_topic"
    max_candidates = 1200

    accepted = []
    examined = []          # full disposition log for the results file (§4)
    seen = set()
    cursor = "*"
    counts = {"fetched": 0, "duplicate_run": 0, "in_corpus": 0, "no_abstract": 0,
              "non_research_title": 0, "failed_ecology": 0, "failed_include": 0,
              "excluded_keywords": 0, "failed_relevance": 0, "relevance_errored": 0, "accepted": 0,
              "claimed_by_other_domain": 0,
              "cache_hit_tokens": 0, "cache_miss_tokens": 0, "completion_tokens": 0}
    t0 = time.time()

    while len(accepted) < per_domain:
        params = {
            "filter": f"{mapping['filter_key']}:{filter_val},has_abstract:true,type:article",
            "per-page": 200, "cursor": cursor, "select": select, "mailto": MAILTO,
        }
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY

        data = None
        delay = 3
        for attempt in range(1, ingest.MAX_FETCH_RETRIES + 1):
            try:
                resp = requests.get("https://api.openalex.org/works", params=params, timeout=20)
                if resp.status_code == 429:
                    wait = int(resp.headers.get("Retry-After", delay))
                    print(f"    rate limited, waiting {wait}s ({attempt}/{ingest.MAX_FETCH_RETRIES})")
                    time.sleep(wait); delay = min(delay * 2, 60); continue
                resp.raise_for_status()
                data = resp.json(); break
            except Exception as e:
                print(f"    fetch failed ({attempt}/{ingest.MAX_FETCH_RETRIES}): {e}")
                time.sleep(delay); delay = min(delay * 2, 60)
        if data is None:
            print(f"    ✗ OpenAlex failed {ingest.MAX_FETCH_RETRIES}x — stopping {domain}")
            break

        results = data.get("results", [])
        next_cursor = data.get("meta", {}).get("next_cursor")
        if not results:
            break

        candidates = []
        for work in results:
            pid = work["id"].split("/")[-1]
            title = work.get("title") or ""
            abstract = ingest.reconstruct_abstract(work.get("abstract_inverted_index"))
            pt = work.get("primary_topic") or {}
            topic_meta = {
                "primary_topic": (pt.get("display_name") if pt else None),
                "subfield": ((pt.get("subfield") or {}).get("display_name") if pt else None),
                "field": ((pt.get("field") or {}).get("display_name") if pt else None),
            }
            counts["fetched"] += 1
            if pid in seen:
                counts["duplicate_run"] += 1
                continue
            seen.add(pid)

            if pid in claimed_ids:
                counts["claimed_by_other_domain"] += 1
                continue

            in_corpus = pid in existing_ids
            if in_corpus:
                counts["in_corpus"] += 1  # counted, NOT skipped — needed for §4b overlap analysis

            rec = {"paper_id": pid, "domain": domain, "title": title,
                   "doi": work.get("doi"), "year": work.get("publication_year"),
                   "in_existing_corpus": in_corpus, **topic_meta}

            if not abstract:
                counts["no_abstract"] += 1
                examined.append({**rec, "disposition": "no_abstract"}); continue
            if ingest.is_non_research_title(title):
                counts["non_research_title"] += 1
                examined.append({**rec, "disposition": "non_research_title"}); continue
            if require_ecology_filter and not ingest.passes_ecology_include_filter(abstract):
                counts["failed_ecology"] += 1
                examined.append({**rec, "disposition": "failed_ecology_filter"}); continue
            if require_include and not ingest.has_any_keyword(abstract, include_keywords):
                counts["failed_include"] += 1
                examined.append({**rec, "disposition": "failed_include_filter"}); continue
            if ingest.has_excluded_keywords(abstract, exclude_keywords) or \
               ingest.has_excluded_keywords(title, exclude_keywords):
                counts["excluded_keywords"] += 1
                examined.append({**rec, "disposition": "excluded_keywords"}); continue
            candidates.append({**rec, "abstract": abstract})

        # LLM relevance filter — same prompt/threshold as production, concurrent within the page.
        if candidates:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=ingest.RELEVANCE_WORKERS) as pool:
                verdicts = list(pool.map(
                    lambda c: ingest.passes_relevance_filter(c["abstract"], c["title"], relevance_prompt),
                    candidates))
            for cand, (passed, errored, usage) in zip(candidates, verdicts):
                if errored:
                    counts["relevance_errored"] += 1
                counts["cache_hit_tokens"] += usage["cache_hit_tokens"]
                counts["cache_miss_tokens"] += usage["cache_miss_tokens"]
                counts["completion_tokens"] += usage["completion_tokens"]
                disp = "accepted" if passed else "failed_relevance"
                if not passed:
                    counts["failed_relevance"] += 1
                elif len(accepted) < per_domain:
                    counts["accepted"] += 1
                    accepted.append(cand)
                else:
                    disp = "accepted_over_target"
                # store abstract only for accepted (keeps file small); full log otherwise
                logrec = {k: v for k, v in cand.items() if k != "abstract"}
                logrec["disposition"] = disp
                logrec["relevance_errored"] = errored
                logrec["usage"] = usage
                if disp.startswith("accepted"):
                    logrec["abstract"] = cand["abstract"]
                examined.append(logrec)
            print(f"    [{domain}] page done: {len(accepted)}/{per_domain} accepted | "
                  f"{counts['fetched']} fetched | {counts['failed_relevance']} rejected | "
                  f"{counts['relevance_errored']} errored | {time.time()-t0:.0f}s elapsed",
                  flush=True)

        if not next_cursor or next_cursor == cursor:
            break
        if counts["fetched"] >= max_candidates:
            print(f"    ⚠ hit max_candidates={max_candidates} with {len(accepted)}/{per_domain} accepted")
            break
        cursor = next_cursor
        time.sleep(0.5)

    counts["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"    {domain}: {len(accepted)}/{per_domain} accepted | "
          f"{counts['fetched']} examined | {counts['failed_relevance']} relevance-rejected | "
          f"{counts['in_corpus']} already in corpus | "
          f"{counts['claimed_by_other_domain']} claimed by an earlier domain this run | "
          f"{counts['elapsed_sec']}s", flush=True)
    return accepted, examined, counts


def main():
    ap = argparse.ArgumentParser(description="Fetch-only OpenAlex Topics pilot (NO production insert).")
    ap.add_argument("--per-domain", type=int, default=9, help="acceptances to collect per domain (~9x11≈100)")
    ap.add_argument("--out", default="data/runs/archive/domain_pilot_2026-07-04.json")
    ap.add_argument("--domains", default="", help="comma-separated subset (default: all 11)")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()] or list(DOMAIN_MAP)
    unknown = [d for d in domains if d not in DOMAIN_MAP]
    if unknown:
        sys.exit(f"Unknown domain(s): {unknown}. Valid: {sorted(DOMAIN_MAP)}")

    # Run domains in claim_priority order (default: after all prioritized ones, in dict order) so
    # an ambiguous paper (e.g. rock-friction matching both geophysics and materials_science) is
    # claimed by the higher-priority (more restrictive) domain first — plan §1.2.
    order_key = {d: i for i, d in enumerate(DOMAIN_MAP)}
    domains = sorted(domains, key=lambda d: (DOMAIN_MAP[d].get("claim_priority", 99), order_key[d]))

    print("Reading existing paper_ids from Supabase (READ-ONLY, for overlap analysis)...")
    existing_ids = ingest.fetch_all_paper_ids()
    print(f"  corpus size: {len(existing_ids)} papers\n")

    out = {
        "pilot_date": "2026-07-04",
        "plan": "PLAN_full_reingest_domain_config_2026-07-04.md",
        "per_domain_target": args.per_domain,
        "existing_corpus_size": len(existing_ids),
        "domain_map": DOMAIN_MAP,
        "domain_run_order": domains,
        "domains": {},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    claimed_ids = set()  # accepted paper_ids, threaded across domains THIS run (claim ordering)
    for domain in domains:
        print(f"[{domain}]  {DOMAIN_MAP[domain]['filter_key']}:{'|'.join(DOMAIN_MAP[domain]['filter_ids'])}", flush=True)
        accepted, examined, counts = fetch_pilot(
            domain, DOMAIN_MAP[domain], args.per_domain, existing_ids, claimed_ids)
        out["domains"][domain] = {"counts": counts, "accepted": accepted, "examined": examined}
        claimed_ids.update(p["paper_id"] for p in accepted)
        # Checkpoint after every domain (not just at the end) so progress/cost-so-far is
        # inspectable, and a kill mid-run doesn't lose already-completed domains.
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)

    total_accepted = sum(len(d["accepted"]) for d in out["domains"].values())

    # Real measured cost from response.usage, per PLAN_relevance_filter_cost_test_2026-07-04.md
    # §3.2/§4 — replaces the old calls x $0.0001483 extrapolation (which assumed 0% cache hits).
    cache_hit = sum(d["counts"]["cache_hit_tokens"] for d in out["domains"].values())
    cache_miss = sum(d["counts"]["cache_miss_tokens"] for d in out["domains"].values())
    completion = sum(d["counts"]["completion_tokens"] for d in out["domains"].values())
    cost = (cache_hit * 0.0028 + cache_miss * 0.14 + completion * 0.28) / 1e6
    cache_ratio = cache_hit / (cache_hit + cache_miss) if (cache_hit + cache_miss) else 0.0

    print(f"\n✓ Wrote {args.out} — {total_accepted} accepted across {len(domains)} domains "
          f"(NO production insert performed)")
    print(f"  measured cost: ${cost:.4f}  |  cache-hit ratio: {cache_ratio:.1%}  "
          f"({cache_hit} hit / {cache_miss} miss / {completion} completion tokens)")


if __name__ == "__main__":
    main()
