"""
currency_check.py — Stage 1 of the Professor Vetting Protocol (GATE B, runs FIRST).

The protocol (v2.x) is a funnel: the cheapest, highest-signal kill gate is funding
currency, and it runs BEFORE the expensive Puzzle query. This script automates that
gate by hitting the real grant/identity APIs that Cowork could not reach:

  - NIH RePORTER   (POST api.reporter.nih.gov/v2/projects/search)  — biomedical/life sci
  - NSF Award API  (GET  api.nsf.gov/services/v1/awards.json)      — physics/eng/geo/eco/materials/social
  - OpenAlex       (GET  api.openalex.org)                         — identity (ORCID) + recent in-window works

For each candidate it resolves identity, finds ACTIVE grants (award period not yet
ended), flags whether the award notice / budget start falls inside the Active Window,
captures the funded aims (grant abstract) verbatim to feed Stage 2 (vet_professor.py),
and emits a Currency Verdict: ONGOING / STALE / UNCLEAR.

It is an ASSISTANT to the professor-vetter agent, not the final word: the agent still
applies the prime-org caveat (P01/U19 listed org != employer), judges whether funded
aims actually match the candidate's mechanism, and runs the adversarial passes.

Usage:
    python currency_check.py --last Lastname --first Firstname
    python currency_check.py --last Bertoldi --first Katia --nsf      # non-NIH domain
    python currency_check.py --batch candidates_currency.json --out currency
    # batch file: list of {last, first, [orcid], [funders:["nih","nsf"]]}

Writes <out>.json (raw, for the agent + Stage 2) and <out>.md (human funnel report).
Network only — no Puzzle server needed (that is Stage 2).
"""

import os
import json
import argparse
import datetime as dt
from urllib import request, parse

TODAY = dt.date.today()
ACTIVE_WINDOW_DAYS = 120          # the strict 3-4 month Active Window (§1)
WINDOW_START = TODAY - dt.timedelta(days=ACTIVE_WINDOW_DAYS)

# OpenAlex asks for a contact address to put requests in its "polite pool" (higher
# rate limits). It used to be a hard-coded personal address; publishing a personal
# email in a public repo just invites scrapers. Set OPENALEX_MAILTO in .env.
# Unset is fine — requests still work, just on the shared rate limit. (2026-08-22)
OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "")

UA = {"User-Agent": f"puzzle-vetting/1.0 (mailto:{OPENALEX_MAILTO})"}


def _get(url, timeout=25):
    req = request.Request(url, headers=UA)
    with request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _post(url, payload, timeout=25):
    data = json.dumps(payload).encode()
    req = request.Request(url, data=data, headers={**UA, "Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _d(s):
    """Parse the assorted date strings the APIs return -> date | None."""
    if not s:
        return None
    s = str(s)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return dt.datetime.strptime(s[:19] if "T" in s else s, fmt).date()
        except ValueError:
            continue
    return None


def _in_window(d):
    return bool(d and WINDOW_START <= d <= TODAY + dt.timedelta(days=400))


# ── NIH RePORTER ──────────────────────────────────────────────────────────────
def nih_reporter(last, first):
    payload = {
        "criteria": {"pi_names": [{"last_name": last, "first_name": first}]},
        "limit": 25,
        "include_fields": ["ProjectTitle", "ProjectNum", "FiscalYear", "AwardNoticeDate",
                           "BudgetStart", "BudgetEnd", "ProjectStartDate", "ProjectEndDate",
                           "Organization", "ContactPiName", "PrincipalInvestigators", "AbstractText"],
    }
    try:
        res = _post("https://api.reporter.nih.gov/v2/projects/search", payload).get("results", [])
    except Exception as e:
        return {"source": "NIH RePORTER", "error": str(e), "active": []}
    # one P01/R01 shows up once per fiscal-year increment (…-13, …-14, …-15). Keep only
    # the latest increment per core project so the grant count isn't inflated.
    import re
    best_by_core = {}
    for r in res:
        end = _d(r.get("project_end_date"))
        if not (end and end >= TODAY):
            continue                                   # not currently active
        core = re.sub(r"^\d*([A-Z]\d{2}[A-Z]{2}\d+).*$", r"\1", r.get("project_num", "") or "")
        prev = best_by_core.get(core)
        if prev is None or _d(r.get("award_notice_date")) and (
                not _d(prev.get("award_notice_date"))
                or _d(r["award_notice_date"]) > _d(prev["award_notice_date"])):
            best_by_core[core] = r
    active = []
    for r in best_by_core.values():
        end = _d(r.get("project_end_date"))
        notice = _d(r.get("award_notice_date"))
        bstart = _d(r.get("budget_start"))
        pis = ", ".join(f"{p.get('first_name','')} {p.get('last_name','')}".strip()
                        for p in (r.get("principal_investigators") or []))
        active.append({
            "project_num": r.get("project_num"),
            "title": r.get("project_title"),
            "org": (r.get("organization") or {}).get("org_name"),
            "contact_pi": r.get("contact_pi_name"),
            "all_pis": pis,
            "award_notice_date": str(notice) if notice else None,
            "budget_start": str(bstart) if bstart else None,
            "budget_end": r.get("budget_end", "")[:10] or None,
            "project_end_date": str(end),
            "in_window_signal": _in_window(notice) or _in_window(bstart),
            "funded_aims": (r.get("abstract_text") or "").strip(),
        })
    active.sort(key=lambda a: a["project_end_date"], reverse=True)
    return {"source": "NIH RePORTER", "active": active}


# ── NSF Award Search ──────────────────────────────────────────────────────────
def nsf_awards(last, first):
    q = parse.urlencode({
        "piLastName": last, "piFirstName": first,
        "printFields": "id,title,piFirstName,piLastName,startDate,expDate,awardeeName,abstractText",
    })
    try:
        res = _get(f"https://api.nsf.gov/services/v1/awards.json?{q}").get("response", {}).get("award", [])
    except Exception as e:
        return {"source": "NSF", "error": str(e), "active": []}
    active = []
    for a in res:
        exp = _d(a.get("expDate"))
        if not (exp and exp >= TODAY):
            continue
        start = _d(a.get("startDate"))
        active.append({
            "award_id": a.get("id"), "title": a.get("title"),
            "org": a.get("awardeeName"),
            "pi": f"{a.get('piFirstName','')} {a.get('piLastName','')}".strip(),
            "start_date": str(start) if start else None,
            "exp_date": str(exp),
            "in_window_signal": _in_window(start),
            "funded_aims": (a.get("abstractText") or "").strip(),
        })
    active.sort(key=lambda a: a["exp_date"], reverse=True)
    return {"source": "NSF", "active": active}


# ── OpenAlex (identity + recent in-window works) ──────────────────────────────
def openalex(last, first, orcid=None):
    try:
        if orcid:
            au = _get(f"https://api.openalex.org/authors/https://orcid.org/{orcid}")
        else:
            res = _get(f"https://api.openalex.org/authors?search={parse.quote(first+' '+last)}&per_page=1")
            au = (res.get("results") or [None])[0]
        if not au:
            return {"source": "OpenAlex", "resolved": False}
        aid = au["id"].rsplit("/", 1)[-1]
        since = str(WINDOW_START)
        works = _get(f"https://api.openalex.org/works?filter=author.id:{aid},"
                     f"from_publication_date:{since}&per_page=5&sort=publication_date:desc")
        recent = [{"title": w.get("title"), "date": w.get("publication_date"),
                   "type": w.get("type")} for w in works.get("results", [])]
        return {
            "source": "OpenAlex", "resolved": True,
            "author_id": aid, "display_name": au.get("display_name"),
            "orcid": au.get("orcid"),
            "last_known_institution": ((au.get("last_known_institutions") or [{}])[0] or {}).get("display_name"),
            "works_count": au.get("works_count"),
            "in_window_works": recent,
        }
    except Exception as e:
        return {"source": "OpenAlex", "resolved": False, "error": str(e)}


def verdict(nih, nsf, oa):
    """Mechanical Currency Verdict. The agent confirms identity/prime-org and aims fit."""
    grants = (nih.get("active") or []) + (nsf.get("active") or [])
    in_window_grant = any(g.get("in_window_signal") for g in grants)
    recent_works = (oa.get("in_window_works") or [])
    if grants:
        v = "ONGOING"
        why = (f"{len(grants)} active grant(s)"
               + (" incl. an in-window award notice/start" if in_window_grant else "")
               + (f"; {len(recent_works)} in-window work(s)" if recent_works else ""))
    elif len(recent_works) >= 2:
        v = "ONGOING"   # secondary-signal path (agent must confirm name-attribution)
        why = f"no active grant found, but {len(recent_works)} in-window works (verify by ORCID)"
    elif recent_works:
        v = "STALE"     # one recent output, no active funding -> likely wrapped
        why = "recent output but no active grant and <2 in-window signals"
    else:
        v = "UNCLEAR"
        why = "no active grant and no in-window output found via APIs (check non-US funders manually)"
    return v, why, grants


def best_funded_aims(grants):
    """Pick the funded-aims text to hand to Stage 2 (longest abstract among active grants)."""
    cand = [g.get("funded_aims", "") for g in grants if g.get("funded_aims")]
    return max(cand, key=len) if cand else ""


def check_one(c):
    last, first = c["last"], c.get("first", "")
    funders = [f.lower() for f in c.get("funders", ["nih", "nsf"])]
    nih = nih_reporter(last, first) if "nih" in funders else {"source": "NIH RePORTER", "active": []}
    nsf = nsf_awards(last, first) if "nsf" in funders else {"source": "NSF", "active": []}
    oa = openalex(last, first, c.get("orcid"))
    v, why, grants = verdict(nih, nsf, oa)
    return {
        "name": f"{first} {last}".strip(),
        "currency_verdict": v, "why": why,
        "stage2_ready": v == "ONGOING",
        "funded_aims_for_stage2": best_funded_aims(grants),
        "nih": nih, "nsf": nsf, "openalex": oa,
        "active_grants": grants,
        "window": {"today": str(TODAY), "active_window_start": str(WINDOW_START)},
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 1 funding-currency kill-gate (Gate B)")
    ap.add_argument("--last"); ap.add_argument("--first", default="")
    ap.add_argument("--orcid")
    ap.add_argument("--nih", action="store_true", help="check NIH only")
    ap.add_argument("--nsf", action="store_true", help="check NSF only")
    ap.add_argument("--batch", help="JSON: list of {last, first, [orcid], [funders]}")
    ap.add_argument("--out", default="currency")
    args = ap.parse_args()

    if args.batch:
        cands = json.load(open(args.batch))
    elif args.last:
        f = []
        if args.nih: f.append("nih")
        if args.nsf: f.append("nsf")
        c = {"last": args.last, "first": args.first}
        if args.orcid: c["orcid"] = args.orcid
        if f: c["funders"] = f
        cands = [c]
    else:
        raise SystemExit("provide --last (+ --first), or --batch FILE")

    rows = []
    for c in cands:
        try:
            r = check_one(c)
            rows.append(r)
            print(f"  {r['currency_verdict']:8} {r['name']}  — {r['why']}")
        except Exception as e:
            print(f"  ERROR    {c.get('last')}: {e}")
            rows.append({"name": c.get("last"), "currency_verdict": "ERROR", "why": str(e)})

    order = {"ONGOING": 0, "STALE": 1, "UNCLEAR": 2, "ERROR": 3}
    rows.sort(key=lambda r: order.get(r["currency_verdict"], 9))
    json.dump(rows, open(f"{args.out}.json", "w"), indent=2)

    L = [f"# Stage 1 — funding-currency (Gate B). Run {TODAY}, Active Window from {WINDOW_START}", "",
         "> Survivors (ONGOING) proceed to Stage 2 (vet_professor.py) using their funded aims.",
         "> The agent must still confirm identity / prime-org caveat and that the aims fit the mechanism.", "",
         "| Candidate | Currency | Active grants | Stage-2 ready | Why |", "|---|---|---|---|---|"]
    for r in rows:
        ng = len(r.get("active_grants", []))
        L.append(f"| {r['name']} | **{r['currency_verdict']}** | {ng} | "
                 f"{'yes' if r.get('stage2_ready') else 'no'} | {r.get('why','')} |")
    L += ["", "---", ""]
    for r in rows:
        L += [f"## {r['name']} — {r['currency_verdict']}", f"*{r.get('why','')}*", ""]
        for g in r.get("active_grants", []):
            if "project_num" in g:   # NIH
                L += [f"- **NIH {g['project_num']}** — {g['title']}",
                      f"  - org: {g['org']} · contact PI: {g['contact_pi']} · PIs: {g['all_pis']}",
                      f"  - award notice: {g['award_notice_date']} · budget: {g['budget_start']}→{g['budget_end']} "
                      f"· project end: {g['project_end_date']} · in-window: {g['in_window_signal']}"]
            else:                    # NSF
                L += [f"- **NSF {g['award_id']}** — {g['title']}",
                      f"  - org: {g['org']} · PI: {g['pi']} · {g['start_date']}→{g['exp_date']} "
                      f"· in-window: {g['in_window_signal']}"]
        oa = r.get("openalex", {})
        if oa.get("resolved"):
            L += ["", f"OpenAlex: {oa.get('display_name')} ({oa.get('orcid') or 'no ORCID'}), "
                  f"{oa.get('last_known_institution')}, {oa.get('works_count')} works."]
            for w in oa.get("in_window_works", []):
                L.append(f"  - in-window: {w['date']} — {w['title']}")
        aims = r.get("funded_aims_for_stage2", "")
        if aims:
            L += ["", "**Funded aims captured (→ Stage 2 query):**", "", "> " + aims[:900].replace("\n", " ")]
        L += ["", "---", ""]
    open(f"{args.out}.md", "w").write("\n".join(L))

    n_ok = sum(1 for r in rows if r["currency_verdict"] == "ONGOING")
    print(f"\nwrote {args.out}.md / .json — {n_ok}/{len(rows)} ONGOING -> proceed to Stage 2")


if __name__ == "__main__":
    main()
