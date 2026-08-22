"""
domain_pilot_analyze.py — the four §4 comparison axes for the domain-boundary pilot.

Reads data/runs/archive/domain_pilot_2026-07-04.json (produced by domain_pilot_ingest.py) and the
existing corpus (READ-ONLY) and reports, per PLAN_domain_pilot_ingest_2026-07-04.md §4:
  a. Domain purity   — lexical flag rate via domain_audit.PROFILES + OpenAlex primary_topic
                       cross-check, vs the historical per-domain rates in docs/domain_audit.md.
  b. Overlap/churn   — fraction of pilot candidates already in the 7,061-paper corpus, and for
                       those, whether the new domain assignment differs from the current one.
  c. Yield/cost      — candidates examined vs accepted per domain + extrapolated DeepSeek cost.
  d. Mechanism check — LLM-scores a sample of accepted papers against the mechanism-family design
                       intent (independent of whether OpenAlex calls the classification correct).

No writes of any kind. Output: markdown to stdout + data/runs/archive/domain_pilot_analysis_2026-07-04.md
"""
import argparse
import json
import os
import sys

from dotenv import load_dotenv
from supabase import create_client

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))  # repo root (for future imports)
sys.path.insert(0, _HERE)                    # scripts/ (domain_audit lives here)
import domain_audit  # PROFILES, score_text  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

# Historical per-domain lexical flag rates (docs/domain_audit.md, 7,061-paper scan).
HIST_FLAG_PCT = {
    "chemistry": 1, "ecology": 0, "economics_finance": 0, "epidemiology": 0, "geophysics": 8,
    "immunology": 0, "materials_science": 1, "mechanical_engineering": 18, "neuroscience": 0,
    "psycholinguistics": 0, "social_dynamics": 4,
}
# OpenAlex field/subfield we EXPECT each redesigned domain's papers to primarily classify into
# (ground-truth cross-check for §4a). Substring match against primary_topic subfield/field.
EXPECT_SUBFIELD = {
    "immunology": "Immunology", "neuroscience": "Neuroscience", "ecology": "Ecology",
    "geophysics": "Geophysics", "mechanical_engineering": "Mechanical Engineering",
    "materials_science": "Mechanics of Materials", "psycholinguistics": None,
    "epidemiology": None, "economics_finance": None, "social_dynamics": None, "chemistry": None,
}
# DeepSeek deepseek-chat pricing (cache-miss) used for the cost extrapolation. Relevance calls are
# ~500 input + a handful output tokens; input dominates. $0.27 / 1M input tokens (2026 published).
DEEPSEEK_INPUT_PER_1M = 0.27
TOKENS_PER_RELEVANCE_CALL = 550


def lexical_flag(assigned, title, abstract):
    """Same rule as domain_audit.lexical_flags: another domain dominates the assigned one."""
    text = f"{title} {abstract}"
    if len(text.strip()) < 30:
        return None
    sc = domain_audit.score_text(text)
    a = sc.get(assigned, 0)
    others = [(d, s) for d, s in sc.items() if d != assigned]
    best_d, best_s = max(others, key=lambda x: x[1]) if others else ("", 0)
    if best_s >= 3 and (best_s - a) >= 2:
        return best_d
    return None


def current_domains(paper_ids):
    """READ-ONLY: current papers.domain for the given in-corpus ids."""
    out = {}
    ids = list(paper_ids)
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        for r in sb.table("papers").select("paper_id, domain").in_("paper_id", chunk).execute().data:
            out[r["paper_id"]] = r["domain"]
    return out


def mechanism_check(samples):
    """LLM-score accepted papers against Puzzle's mechanism-family design intent (§4d)."""
    from openai import OpenAI
    ds = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    families = ("cascade, threshold_driven_failure, network_propagation, diffusion_mediated_transport, "
                "feedback_loop, oscillatory_equilibrium, phase_transition, self_organization")
    results = []
    for s in samples:
        prompt = (
            "Puzzle is a cross-domain research-matching corpus. A paper is VALUABLE to it only if it "
            "reports a transferable DYNAMICAL MECHANISM — one of: " + families + ". A paper that is "
            "correctly classified by field but is purely descriptive/synthesis/clinical/measurement "
            "with NO such mechanism is NOT valuable.\n\n"
            f"Title: {s['title']}\nAbstract: {(s.get('abstract') or '')[:1500]}\n\n"
            "Answer in exactly this form: '<YES|NO> | <mechanism family or none> | <=8-word reason'.")
        try:
            r = ds.chat.completions.create(model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}], temperature=0.0, max_tokens=40)
            verdict = r.choices[0].message.content.strip()
        except Exception as e:
            verdict = f"ERROR | none | {e}"
        results.append({"domain": s["domain"], "title": s["title"][:70], "verdict": verdict})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="data/runs/archive/domain_pilot_2026-07-04.json")
    ap.add_argument("--out", default="data/runs/archive/domain_pilot_analysis_2026-07-04.md")
    ap.add_argument("--mechanism-sample", type=int, default=18)
    args = ap.parse_args()

    data = json.load(open(args.pilot))
    domains = data["domains"]
    corpus_n = data["existing_corpus_size"]
    L = [f"# Domain pilot analysis — {data['pilot_date']}", "",
         f"Pilot: `{args.pilot}` · target {data['per_domain_target']}/domain · "
         f"existing corpus {corpus_n} papers.", ""]

    # ---- (a) PURITY --------------------------------------------------------------------------
    L += ["## a. Domain purity", "",
          "| domain | accepted | lexical-flagged | new rate | historical | primary_topic aligned |",
          "|---|---|---|---|---|---|"]
    all_accepted = []
    for dom, d in domains.items():
        acc = d["accepted"]
        all_accepted += acc
        flagged = sum(1 for p in acc if lexical_flag(dom, p["title"], p.get("abstract", "")))
        exp = EXPECT_SUBFIELD.get(dom)
        if exp:
            aligned = sum(1 for p in acc if exp.lower() in ((p.get("subfield") or "") + " " + (p.get("field") or "")).lower())
            aln = f"{aligned}/{len(acc)}"
        else:
            aln = "n/a (topic-filtered)"
        rate = f"{100*flagged/max(1,len(acc)):.0f}%"
        L.append(f"| {dom} | {len(acc)} | {flagged} | {rate} | {HIST_FLAG_PCT.get(dom,'?')}% | {aln} |")

    # ---- (b) OVERLAP / CHURN -----------------------------------------------------------------
    L += ["", "## b. Overlap / churn vs existing corpus", ""]
    accepted_in_corpus = [p for p in all_accepted if p["in_existing_corpus"]]
    examined_in_corpus_total = sum(d["counts"]["in_corpus"] for d in domains.values())
    examined_total = sum(d["counts"]["fetched"] for d in domains.values())
    cur = current_domains([p["paper_id"] for p in accepted_in_corpus])
    same = sum(1 for p in accepted_in_corpus if cur.get(p["paper_id"]) == p["domain"])
    diff = len(accepted_in_corpus) - same
    L += [f"- Candidates examined: **{examined_total}**; already in corpus: **{examined_in_corpus_total}** "
          f"({100*examined_in_corpus_total/max(1,examined_total):.0f}%).",
          f"- Accepted papers already in corpus: **{len(accepted_in_corpus)}/{len(all_accepted)}** "
          f"({100*len(accepted_in_corpus)/max(1,len(all_accepted)):.0f}%).",
          f"- Of those in-corpus accepted, new domain **matches** current label: **{same}**; "
          f"**differs (would relabel): {diff}**.", ""]
    if diff:
        L += ["| paper_id | current domain | new domain | title |", "|---|---|---|---|"]
        for p in accepted_in_corpus:
            c = cur.get(p["paper_id"])
            if c != p["domain"]:
                L.append(f"| {p['paper_id']} | {c} | {p['domain']} | {p['title'][:60]} |")
        L.append("")

    # ---- (c) YIELD / COST --------------------------------------------------------------------
    L += ["## c. Yield / cost", "",
          "| domain | examined | accepted | reached LLM | relevance-rejected | acceptance of LLM'd |",
          "|---|---|---|---|---|---|"]
    total_llm_calls = 0
    for dom, d in domains.items():
        c = d["counts"]
        llmd = sum(1 for e in d["examined"] if e["disposition"] in
                   ("accepted", "accepted_over_target", "failed_relevance"))
        total_llm_calls += llmd
        acc_of_llm = f"{100*c['accepted']/max(1,llmd):.0f}%"
        L.append(f"| {dom} | {c['fetched']} | {c['accepted']} | {llmd} | {c['failed_relevance']} | {acc_of_llm} |")
    pilot_cost = total_llm_calls * TOKENS_PER_RELEVANCE_CALL / 1e6 * DEEPSEEK_INPUT_PER_1M
    # extrapolate to a full corpus-sized re-pull (~7,061 accepted). Scale LLM calls by the pilot's
    # accepted->LLM'd ratio to estimate calls needed to accept a full corpus.
    total_accepted = sum(d["counts"]["accepted"] for d in domains.values())
    calls_per_accept = total_llm_calls / max(1, total_accepted)
    full_calls = calls_per_accept * corpus_n
    full_cost = full_calls * TOKENS_PER_RELEVANCE_CALL / 1e6 * DEEPSEEK_INPUT_PER_1M
    L += ["",
          f"- Pilot DeepSeek relevance calls: **{total_llm_calls}** → ~**${pilot_cost:.3f}**.",
          f"- LLM calls per accepted paper: **{calls_per_accept:.1f}**.",
          f"- Extrapolated to a {corpus_n}-paper re-pull: ~**{full_calls:,.0f}** calls → "
          f"~**${full_cost:.2f}** in DeepSeek relevance filtering.", ""]

    # ---- (d) MECHANISM SPOT CHECK ------------------------------------------------------------
    # even sample across domains
    sample = []
    per = max(1, args.mechanism_sample // len(domains))
    for dom, d in domains.items():
        sample += d["accepted"][:per]
    sample = sample[:args.mechanism_sample]
    L += ["## d. Mechanism-relevance spot check (LLM)", "",
          f"Sample of {len(sample)} accepted papers scored for transferable-mechanism value:", "",
          "| domain | verdict | title |", "|---|---|---|"]
    mres = mechanism_check(sample)
    yes = sum(1 for m in mres if m["verdict"].upper().startswith("YES"))
    for m in mres:
        L.append(f"| {m['domain']} | {m['verdict']} | {m['title']} |")
    L += ["", f"**Mechanism-positive: {yes}/{len(mres)} ({100*yes/max(1,len(mres)):.0f}%).**", ""]

    report = "\n".join(L)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(report)
    print(report)
    print(f"\n(written to {args.out})")


if __name__ == "__main__":
    main()
