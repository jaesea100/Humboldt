#!/usr/bin/env python3
"""
phrase_inventory.py — Step 0 for the phrase-hygiene scope (SCOPE_phrase_hygiene_2026-06-11.md).

Two jobs:
  1. Refresh the phrase->family collision inventory against the LIVE 10-domain
     corpus (the numbers in P3_family_discriminative_phrases.md are stale, 7-domain).
  2. Settle the phrasing-vs-mislabel FORK for the new domains: are the
     cascade-labeled, threshold_gating papers from economics_finance /
     social_dynamics / chemistry genuinely CASCADE (a phrasing fix is enough) or
     genuinely THRESHOLD mislabeled as cascade (needs reclassification)?

No writes. Read-only. Outputs:
    phrase_inventory.md                 — human-readable report
    phrase_inventory_collisions.csv     — phrase x family matrix
    phrase_inventory_fork_sample.csv    — sample papers for the fork judgment

Run:  python phrase_inventory.py
"""
import os, csv, sys
from collections import defaultdict, Counter
from supabase import create_client


def _load_env():
    """Source .env next to this script if vars aren't already in the environment
    (mirrors run_checks.sh's `set -a; source .env`)."""
    if os.environ.get("SUPABASE_URL"):
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
try:
    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
except KeyError as e:
    sys.exit(f"Missing {e} — run from the puzzle folder so .env is found, "
             f"or `set -a; source .env; set +a` first.")

NEW_DOMAINS = {"economics_finance", "social_dynamics", "chemistry"}
# the known shared "magnet" phrases we want cascade/threshold pulled OFF of
MAGNETS = {
    "perturbation exceeding system recovery threshold",
    "progressive load accumulation at interfaces",
    "sustained resource depletion across networked populations",
    "localized stress concentration exceeding threshold",
}
SAMPLE_N = 25  # papers to dump for the fork judgment


def fetch_all(table, cols, page=1000):
    rows, start = [], 0
    while True:
        chunk = sb.table(table).select(cols).range(start, start + page - 1).execute().data
        if not chunk:
            break
        rows.extend(chunk)
        if len(chunk) < page:
            break
        start += page
    return rows


def main():
    print("Fetching pass_3 ...")
    p3 = fetch_all("pass_3",
                   "paper_id, mechanism_family, structural_principle, system_dynamics, domain_neutral_input")
    print(f"  {len(p3)} pass_3 rows")
    print("Fetching papers (paper_id -> domain, title, abstract) ...")
    papers = fetch_all("papers", "paper_id, domain, title, abstract")
    dom = {p["paper_id"]: (p.get("domain") or "").lower().replace(" ", "_") for p in papers}
    meta = {p["paper_id"]: p for p in papers}
    print(f"  {len(papers)} papers")

    # ── 1. phrase -> {family: count}, plus per-phrase domain spread ──────────
    phrase_fam = defaultdict(Counter)
    phrase_dom = defaultdict(Counter)
    for r in p3:
        ph = (r.get("domain_neutral_input") or "").strip()
        fam = (r.get("mechanism_family") or "").strip()
        d = dom.get(r["paper_id"], "")
        if ph:
            phrase_fam[ph][fam] += 1
            if d:
                phrase_dom[ph][d] += 1

    collisions = sorted(phrase_fam.items(),
                        key=lambda kv: (len(kv[1]), sum(kv[1].values())), reverse=True)

    # ── 2. new-domain pile-up: which phrases, how many on magnets ────────────
    newdom_phrase = defaultdict(Counter)   # domain -> phrase -> count
    newdom_magnet = Counter()              # domain -> #papers sitting on a magnet phrase
    for r in p3:
        d = dom.get(r["paper_id"], "")
        if d in NEW_DOMAINS:
            ph = (r.get("domain_neutral_input") or "").strip()
            newdom_phrase[d][ph] += 1
            if ph in MAGNETS:
                newdom_magnet[d] += 1

    # ── 3. threshold corpus depth per domain (the G1 corpus-gap check) ───────
    fam_dom = defaultdict(Counter)         # family -> domain -> count
    for r in p3:
        fam = (r.get("mechanism_family") or "").strip()
        d = dom.get(r["paper_id"], "")
        if fam and d:
            fam_dom[fam][d] += 1

    # ── 4. THE FORK: cascade-labeled + threshold_gating papers in new domains ─
    fork = []
    for r in p3:
        d = dom.get(r["paper_id"], "")
        if (d in NEW_DOMAINS
                and r.get("mechanism_family") == "cascading_amplification"
                and r.get("structural_principle") == "threshold_gating"):
            m = meta.get(r["paper_id"], {})
            fork.append({
                "paper_id": r["paper_id"], "domain": d,
                "system_dynamics": r.get("system_dynamics"),
                "domain_neutral_input": r.get("domain_neutral_input"),
                "title": (m.get("title") or "")[:140],
                "abstract": (m.get("abstract") or "")[:400],
            })

    # ── write collisions csv ─────────────────────────────────────────────────
    all_fams = sorted({f for c in phrase_fam.values() for f in c})
    with open("phrase_inventory_collisions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phrase", "n_papers", "n_families"] + all_fams)
        for ph, fam_c in collisions:
            w.writerow([ph, sum(fam_c.values()), len(fam_c)] + [fam_c.get(f, 0) for f in all_fams])

    with open("phrase_inventory_fork_sample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["paper_id", "domain", "system_dynamics",
                                           "domain_neutral_input", "title", "abstract"])
        w.writeheader()
        for row in fork[:SAMPLE_N]:
            w.writerow(row)

    # ── write md report ──────────────────────────────────────────────────────
    L = ["# Phrase inventory — Step 0 (live corpus)", ""]
    L += [f"- pass_3 rows: **{len(p3)}**, papers: **{len(papers)}**",
          f"- distinct phrases: **{len(phrase_fam)}**",
          f"- shared (>1 family): **{sum(1 for c in phrase_fam.values() if len(c) > 1)}**", ""]

    L += ["## 1. Worst phrase collisions (phrase shared across families)", "",
          "| phrase | papers | #fam | top families (count) |", "|---|---|---|---|"]
    for ph, fam_c in collisions[:15]:
        tops = ", ".join(f"{f.split('_')[0]}:{n}" for f, n in fam_c.most_common(5))
        L.append(f"| {ph[:46]} | {sum(fam_c.values())} | {len(fam_c)} | {tops} |")

    L += ["", "## 2. New-domain pile-up (econ/social/chemistry)", "",
          "| domain | papers on magnet phrases | top phrase landed on |", "|---|---|---|"]
    for d in sorted(NEW_DOMAINS):
        top = newdom_phrase[d].most_common(1)
        topstr = f"{top[0][0][:40]} ({top[0][1]})" if top else "-"
        total_d = sum(newdom_phrase[d].values())
        L.append(f"| {d} | {newdom_magnet[d]}/{total_d} | {topstr} |")

    L += ["", "## 3. threshold_driven_failure depth by domain (G1 corpus-gap check)", "",
          "| domain | threshold papers |", "|---|---|"]
    for d, n in fam_dom.get("threshold_driven_failure", Counter()).most_common():
        flag = "  <- NEW" if d in NEW_DOMAINS else ""
        L.append(f"| {d} | {n}{flag} |")

    L += ["", "## 4. THE FORK — cascade-labeled + threshold_gating papers in new domains", "",
          f"Count: **{len(fork)}** papers. These are the G1 culprits: labeled "
          "`cascading_amplification` but with `threshold_gating` principle, from the new domains.",
          "",
          "**Read the sample in `phrase_inventory_fork_sample.csv` and judge:**",
          "- If they genuinely describe *amplifying chain-reactions* → the label is right, "
          "the problem is only the phrase collision → **phrasing fix is sufficient.**",
          "- If they genuinely describe *crossing a critical point to an abrupt state change* "
          "(financial/social tipping, phase transition) → the label is WRONG → "
          "**reclassification needed, not just rephrasing.**", "",
          "Per-domain breakdown of these fork papers:"]
    fork_dom = Counter(r["domain"] for r in fork)
    for d, n in fork_dom.most_common():
        L.append(f"- {d}: {n}")

    open("phrase_inventory.md", "w").write("\n".join(L) + "\n")

    # ── console summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print(f"distinct phrases: {len(phrase_fam)} | shared across families: "
          f"{sum(1 for c in phrase_fam.values() if len(c) > 1)}")
    print(f"\nTop 6 collisions (phrase | papers | #families):")
    for ph, fam_c in collisions[:6]:
        print(f"  {sum(fam_c.values()):>5}  {len(fam_c)}fam  {ph[:50]}")
    print(f"\nFORK papers (cascade+threshold_gating, new domains): {len(fork)}")
    for d, n in fork_dom.most_common():
        print(f"  {d}: {n}")
    th = fam_dom.get("threshold_driven_failure", Counter())
    print(f"\nthreshold_driven_failure depth in new domains: "
          + ", ".join(f"{d}:{th.get(d,0)}" for d in sorted(NEW_DOMAINS)))
    print("\nWrote: phrase_inventory.md, phrase_inventory_collisions.csv, "
          "phrase_inventory_fork_sample.csv")
    print("=" * 64)


if __name__ == "__main__":
    main()
