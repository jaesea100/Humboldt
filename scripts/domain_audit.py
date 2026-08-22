"""
domain_audit.py — find papers whose assigned `domain` doesn't match their content.

Motivation: domain comes from the OpenAlex concept bucket a paper was ingested
under, with NO check that it matches the abstract. The pre-flight already caught
fracture/materials papers tagged `geophysics`. A wrong domain fakes cross-domain
hits, inflates cross_domain_retrieval, and skews the domain cap. This audits it.

Two stages:
  1. LEXICAL scan (free, all papers): score each abstract+title against per-domain
     keyword profiles; flag papers where another domain clearly dominates the
     assigned one. Triage, not truth — high recall, some false positives.
  2. --verify (LLM, flagged subset only): ask DeepSeek for the best-fit domain and
     confirm the mismatch. Authoritative, bounded cost.

Usage:
    python domain_audit.py                  # lexical scan -> domain_audit.{md,csv}
    python domain_audit.py --verify         # + LLM-confirm the flagged subset
    python domain_audit.py --verify --max-verify 150
Reads SUPABASE_URL / SUPABASE_SERVICE_KEY (and DEEPSEEK_API_KEY for --verify) from .env.
"""

import os
import re
import csv
import argparse
from collections import Counter, defaultdict

from dotenv import load_dotenv
from supabase import create_client

load_dotenv(".env")
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

# Discriminative term profiles per corpus domain. Triage signal, not a classifier.
PROFILES = {
    "ecology": ["predator", "prey", "trophic", "ecosystem", "species", "population",
                "food web", "biodiversity", "habitat", "forag", "herbivore", "abundance",
                "niche", "extinction", "savanna", "plankton", "community"],
    "geophysics": ["seismic", "earthquake", "fault", "tectonic", "crust", "mantle",
                   "geolog", "rupture", "subduction", "lithospher", "volcan", "geophysic",
                   "aftershock", "epicenter", "magnitude"],
    "immunology": ["immune", "t cell", "t-cell", "macrophage", "cytokine", "inflamm",
                   "antigen", "antibody", "lymphocyte", "treg", "tlr", "pathogen",
                   "innate immun", "adaptive immun", "interleukin", "nf-kb", "foxp3"],
    "materials_science": ["crack", "fracture", "fatigue", "polymer", "composite",
                          "microstructur", "grain", "alloy", "brittle", "toughness",
                          "stress intensity", "dislocation", "hydrogel", "ceramic",
                          "tensile", "cleavage", "notch", "steel"],
    "mechanical_engineering": ["beam", "stiffness", "deformation", "bending", "vibration",
                               "actuator", "gear", "buckling", "torque", "shaft",
                               "load-bearing", "compliance", "lattice"],
    "neuroscience": ["neuron", "synap", "brain", "cortex", "hippocamp", "plasticity",
                     "axon", "dendrit", "spike", "neural circuit", "neural network", "ltp",
                     "glia", "cortical", "presynaptic", "postsynaptic"],
    "psycholinguistics": ["language", "linguistic", "phonolog", "syntax", "lexical",
                          "speech", "word recognition", "bilingual", "grammar",
                          "sentence", "reading", "morpholog"],
    "epidemiology": ["epidemic", "outbreak", "transmission", "sir model", "seir", "r0",
                     "contact network", "disease spread", "prevalence", "incidence",
                     "vaccination", "pandemic", "infectious disease"],
    "economics_finance": ["systemic risk", "financial", "contagion", "interbank", "bank",
                          "liquidity", "default", "credit", "market crash", "bubble",
                          "asset", "portfolio", "economic", "monetary", "debt"],
    "social_dynamics": ["collective behavior", "information cascade", "diffusion of innovation",
                        "opinion dynamics", "social contagion", "adoption", "norm", "crowd",
                        "peer", "social network", "behavioral cascade", "critical mass", "society"],
    "chemistry": ["chemical reaction", "reaction-diffusion", "autocataly", "oscillating reaction",
                  "belousov", "zhabotinsky", "reactant", "reagent", "stoichiometr", "kinetics",
                  "catalyst", "concentration gradient", "chemical oscillator", "bistab"],
}


def score_text(text):
    t = text.lower()
    scores = {}
    for dom, terms in PROFILES.items():
        scores[dom] = sum(1 for kw in terms if kw in t)
    return scores


def fetch_papers():
    out, i, page = [], 0, 1000
    while True:
        rows = sb.table("papers").select("paper_id, domain, title, abstract") \
                 .range(i, i + page - 1).execute().data
        if not rows:
            break
        out.extend(rows)
        if len(rows) < page:
            break
        i += page
    return out


def lexical_flags(papers, min_other=3, margin=2):
    flags = []
    for p in papers:
        assigned = (p.get("domain") or "").lower()
        text = f"{p.get('title','')} {p.get('abstract','')}"
        if len(text.strip()) < 30:
            continue
        sc = score_text(text)
        a_score = sc.get(assigned, 0)
        others = [(d, s) for d, s in sc.items() if d != assigned]
        best_d, best_s = max(others, key=lambda x: x[1]) if others else ("", 0)
        # flag when another domain clearly dominates the assigned label
        if best_s >= min_other and (best_s - a_score) >= margin:
            flags.append({
                "paper_id": p["paper_id"], "assigned": assigned,
                "suggested": best_d, "assigned_score": a_score, "suggested_score": best_s,
                "gap": best_s - a_score, "title": (p.get("title") or "")[:120],
            })
    flags.sort(key=lambda r: r["gap"], reverse=True)
    return flags


def llm_verify(flags, max_verify):
    from openai import OpenAI
    ds = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    doms = ", ".join(PROFILES.keys())
    id2 = {f["paper_id"]: f for f in flags[:max_verify]}
    rows = {}
    for i in range(0, len(id2), 100):
        ids = list(id2)[i:i + 100]
        for r in sb.table("papers").select("paper_id, title, abstract").in_("paper_id", ids).execute().data:
            rows[r["paper_id"]] = r
    confirmed = 0
    for pid, f in id2.items():
        r = rows.get(pid, {})
        text = f"{r.get('title','')}\n{(r.get('abstract') or '')[:1500]}"
        prompt = (f"Which ONE scientific domain best fits this paper? Choose exactly one of: {doms}. "
                  f"Reply with only the domain string.\n\n{text}")
        try:
            resp = ds.chat.completions.create(model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}], temperature=0.0, max_tokens=20)
            pred = resp.choices[0].message.content.strip().lower()
            pred = next((d for d in PROFILES if d in pred), pred)
        except Exception as e:
            pred = f"error:{e}"
        f["llm_domain"] = pred
        f["llm_confirms_mismatch"] = (pred in PROFILES and pred != f["assigned"])
        if f["llm_confirms_mismatch"]:
            confirmed += 1
    return confirmed


def apply_relabels(flags, out_prefix):
    """Write LLM-confirmed domain corrections back to papers.domain.
    Only touches flags where the LLM both confirmed a mismatch AND named a valid
    domain. Writes a reversible backup (paper_id, old, new, title) FIRST."""
    import csv as _csv
    from datetime import datetime
    to_fix = [f for f in flags
              if f.get("llm_confirms_mismatch") and f.get("llm_domain") in PROFILES]
    if not to_fix:
        print("  no confirmed relabels to apply")
        return 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = f"{out_prefix}_relabel_backup_{stamp}.csv"
    with open(backup, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["paper_id", "old_domain", "new_domain", "title"])
        for f in to_fix:
            w.writerow([f["paper_id"], f["assigned"], f["llm_domain"], f["title"]])
    print(f"  backup written: {backup}  ({len(to_fix)} rows) — revert with this if needed")
    applied = 0
    for f in to_fix:
        try:
            sb.table("papers").update({"domain": f["llm_domain"]}).eq("paper_id", f["paper_id"]).execute()
            applied += 1
        except Exception as e:
            print(f"  update failed for {f['paper_id']}: {e}")
    print(f"  relabeled {applied}/{len(to_fix)} papers in papers.domain "
          f"(no re-embedding needed — domain is metadata only)")
    return applied


def revert_relabels(path):
    """Restore papers.domain from a relabel backup CSV (paper_id, old_domain, ...)."""
    import csv as _csv
    with open(path) as fh:
        rows = list(_csv.DictReader(fh))
    done = 0
    for r in rows:
        try:
            sb.table("papers").update({"domain": r["old_domain"]}).eq("paper_id", r["paper_id"]).execute()
            done += 1
        except Exception as e:
            print(f"  revert failed for {r['paper_id']}: {e}")
    print(f"reverted {done}/{len(rows)} papers to their pre-relabel domain")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="LLM-confirm the flagged subset")
    ap.add_argument("--apply", action="store_true",
                    help="LLM-verify ALL flags and WRITE confirmed corrections to papers.domain")
    ap.add_argument("--revert", metavar="BACKUP_CSV",
                    help="restore papers.domain from a relabel backup CSV, then exit")
    ap.add_argument("--max-verify", type=int, default=150)
    ap.add_argument("--min-other", type=int, default=3)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--out", default="domain_audit")
    args = ap.parse_args()

    if args.revert:
        revert_relabels(args.revert)
        return

    papers = fetch_papers()
    flags = lexical_flags(papers, args.min_other, args.margin)
    flagged_by_assigned = Counter(f["assigned"] for f in flags)
    confusion = Counter((f["assigned"], f["suggested"]) for f in flags)

    # --apply implies verifying EVERY flag (not just the sample) so the ~1-2%
    # lexical false positives don't get mis-corrected.
    confirmed = None
    if args.apply and flags:
        confirmed = llm_verify(flags, len(flags))
        apply_relabels(flags, args.out)
    elif args.verify and flags:
        confirmed = llm_verify(flags, args.max_verify)

    # CSV (full flag list)
    with open(f"{args.out}.csv", "w", newline="") as fh:
        cols = ["paper_id", "assigned", "suggested", "assigned_score", "suggested_score",
                "gap", "title"] + (["llm_domain", "llm_confirms_mismatch"] if (args.verify or args.apply) else [])
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in flags:
            w.writerow(f)

    # Markdown summary
    L = ["# Domain-label audit", "",
         f"- papers scanned: **{len(papers)}**",
         f"- lexically flagged (likely mislabeled): **{len(flags)}**  "
         f"({100*len(flags)/max(1,len(papers)):.1f}%)"]
    if confirmed is not None:
        n = len(flags) if args.apply else min(len(flags), args.max_verify)
        verb = "relabeled" if args.apply else "confirmed mismatches"
        L.append(f"- LLM-{verb} (of {n} verified): **{confirmed}** ({100*confirmed/max(1,n):.0f}%)")
    L += ["", "## Flag rate by assigned domain", "",
          "| assigned domain | total | flagged | rate |", "|---|---|---|---|"]
    totals = Counter((p.get("domain") or "").lower() for p in papers)
    for d in sorted(totals):
        fl = flagged_by_assigned.get(d, 0)
        L.append(f"| {d} | {totals[d]} | {fl} | {100*fl/max(1,totals[d]):.0f}% |")
    L += ["", "## Top mislabel directions (assigned → suggested)", "",
          "| assigned → suggested | count |", "|---|---|"]
    for (a, s), c in confusion.most_common(12):
        L.append(f"| {a} → {s} | {c} |")
    L += ["", "## Worst 25 flagged papers", "",
          "| assigned | suggested | gap | " + ("llm | " if (args.verify or args.apply) else "") + "title |",
          "|---|---|---|" + ("---|" if (args.verify or args.apply) else "") + "---|"]
    for f in flags[:25]:
        llm = f"{f.get('llm_domain','')} | " if (args.verify or args.apply) else ""
        L.append(f"| {f['assigned']} | {f['suggested']} | {f['gap']} | {llm}{f['title']} |")
    with open(f"{args.out}.md", "w") as fh:
        fh.write("\n".join(L))

    n_verified = len(flags) if args.apply else min(len(flags), args.max_verify)
    verb = "relabeled" if args.apply else "LLM-confirmed"
    print(f"scanned {len(papers)}, flagged {len(flags)} "
          f"({100*len(flags)/max(1,len(papers)):.1f}%)"
          + (f", {verb} {confirmed}/{n_verified}" if confirmed is not None else "")
          + f"  ->  {args.out}.md / .csv")


if __name__ == "__main__":
    main()
