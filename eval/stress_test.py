"""
stress_test.py — the stress test you run (28 tests, categories A–H).
Thin wrapper over stress_test_base.py (test cases + scoring), which it imports.

Thin OVERRIDE over stress_test_base.py. Imports the whole harness and
changes only the abstraction scorer + adds tooling. All 🟢 free/local.

  CHANGE A — paper-level provenance (§3.3.1). The v2 scorer reported a bare
    "Violations: [...]" with NO paper_id and only the first two entries, so E3's
    persistent 0.00 was untraceable. v3 attaches paper_id + domain + field +
    exact term to every violation and surfaces them in the saved note and via a
    standalone diagnostic.

  CHANGE B — consistent matching (§3.3.2). v2 used bare substring `in` for the
    normative check over a string that INCLUDED structural_principle (a controlled
    ontology token, not prose), while the banned-word check correctly used token
    matching. v3:
      * scopes ALL checks to the neutral fields (domain_neutral_input/output) only;
      * uses word-START boundary regex for normative STEMS (so "optimiz" matches
        "optimization" but not a mid-word coincidence);
      * keeps exact-token matching for banned domain words (as v2 intended);
      * keeps phrase-substring for low-info outputs (they are multi-word phrases).
    Net: removes a class of false positives (the most likely cause of E3) without
    weakening real-leak detection. A metric rise here means the metric was wrong
    before — NOT that retrieval improved. Label it as such.

  Scoring semantics: score = (clean papers) / (checked papers) — i.e. a paper
    counts once regardless of how many terms it trips. Identical to v2 at the
    fully-failing end (all violate → 0.00) but more interpretable in between.

  CHANGE C — test tiers (§3.3.3): TEST_TIERS classifies each test as
    core / boundary / corpus_gap so the headline pass-rate can be computed over
    `core` only and stop oscillating on irreducible ambiguity (G2) or known gaps
    (D3, H7).

Run the full suite (uses the patched scorer; writes provenance into the note):
    python stress_test.py --server <url> [--categories ABCDEFGH] ...
Diagnose E3 (or any query) at the paper level:
    python stress_test.py --explain-abstraction --server <url> "QUERY"
"""

import re
import os
import sys
import time
import uuid
import argparse
from datetime import datetime, timezone

import stress_test_base as base
from stress_test_base import (
    PuzzleClient,
    NORMATIVE_TERMS, BANNED_DOMAIN_WORDS, LOW_INFO_OUTPUTS,
)

# --------------------------------------------------
# CHANGE C — test tiers
# --------------------------------------------------
TEST_TIERS = {
    # retired: deliberately NOT a target — excluded from all pass-rate counts.
    # H7 tests hierarchical_load_distribution, retired 2026-07-05: the family is
    # genuinely near-empty corpus-wide (6/11,850) even after a dedicated 900-paper
    # structural_mechanics domain — its content correctly absorbs into
    # resource_constrained_optimization + adaptive_structural_response, so it's not a
    # distinct mechanism we retrieve for. Not a gap to fill; a non-target.
    "H7": "retired",
    # corpus gaps: the right paper does not exist; keep to detect future growth
    "D3": "corpus_gap",   # toughness/brittleness tradeoff as primary mechanism
    # boundary: genuine ontological ambiguity, scored separately not in headline
    "G2": "boundary",     # cascading_amplification ↔ network_propagation
    # everything else defaults to "core" (see tier_of)
}


def tier_of(test_id_or_category):
    """Return tier for a test id like 'G2' (or a category letter as last resort)."""
    return TEST_TIERS.get(test_id_or_category, "core")


# --------------------------------------------------
# CHANGE A + B — abstraction scorer with provenance + consistent matching
# --------------------------------------------------

def _normative_hits(text):
    hits = []
    for term in NORMATIVE_TERMS:
        # word-START boundary so stems match the head of a word, not mid-word
        if re.search(r"\b" + re.escape(term), text):
            hits.append(term)
    return hits


def _banned_hits(text):
    tokens = set(re.findall(r"[a-z]+", text))   # exact tokens, lowercased
    return [w for w in BANNED_DOMAIN_WORDS if w in tokens]


def _lowinfo_hits(text):
    return [li for li in LOW_INFO_OUTPUTS if li in text]


def abstraction_violations(results):
    """
    Returns a structured list of violations across the top-5 results:
      {paper_id, domain, type, term, field, value}
    Scoped to neutral fields only (domain_neutral_input/output).
    """
    out = []
    for r in results[:5]:
        dni = (r.get("domain_neutral_input", "") or "").lower()
        dno = (r.get("domain_neutral_output", "") or "").lower()
        if not (dni or dno):
            continue
        pid = r.get("paper_id")
        dom = r.get("domain", "")
        for field_name, val in (("domain_neutral_input", dni), ("domain_neutral_output", dno)):
            for t in _normative_hits(val):
                out.append({"paper_id": pid, "domain": dom, "type": "normative",
                            "term": t, "field": field_name, "value": val[:80]})
            for w in _banned_hits(val):
                out.append({"paper_id": pid, "domain": dom, "type": "domain_contamination",
                            "term": w, "field": field_name, "value": val[:80]})
        # low-info applies to the OUTPUT field only (as in v2)
        for li in _lowinfo_hits(dno):
            out.append({"paper_id": pid, "domain": dom, "type": "low_info",
                        "term": li, "field": "domain_neutral_output", "value": dno[:80]})
    return out


def score_abstraction_validity(results):
    """v3 scorer — drop-in replacement for base.score_abstraction_validity."""
    if not results:
        return 0.5, "No results"

    checked = 0
    violating_papers = set()
    viols = []
    for r in results[:5]:
        dni = (r.get("domain_neutral_input", "") or "").lower()
        dno = (r.get("domain_neutral_output", "") or "").lower()
        if not (dni or dno):
            continue
        checked += 1

    if checked == 0:
        return 0.5, "No pass3 data found"

    viols = abstraction_violations(results)
    for v in viols:
        violating_papers.add(v["paper_id"])

    score = max(0.0, 1.0 - (len(violating_papers) / checked))

    if not viols:
        note = f"clean ({checked} checked)"
    else:
        # compact, paper-level, machine-greppable provenance
        shown = "; ".join(
            f"{(v['paper_id'] or '?')[:24]}|{v['domain']}|{v['type']}:'{v['term']}'@{v['field'].split('_')[-1]}"
            for v in viols[:4]
        )
        more = "" if len(viols) <= 4 else f" (+{len(viols)-4} more)"
        note = f"{len(violating_papers)}/{checked} papers violate — {shown}{more}"
    return round(score, 3), note


# Belt-and-suspenders: also patch the base global (harmless; keeps any direct
# base.* callers consistent). The AUTHORITATIVE wiring, however, is the
# reproduced run_test()/main() below, which call the v3 scorer by DIRECT local
# reference — so the suite uses it regardless of import/lookup timing. This
# removes the Phase-2 failure mode where the suite header said "v2.1" and E3
# kept scoring 0.00 because base.run_test resolved the v2 scorer.
base.score_abstraction_validity = score_abstraction_validity


# --------------------------------------------------
# REPRODUCED RUNNER — guarantees the v3 scorer is used
# Mirror of stress_test_base.run_test / main, but:
#   * abstraction validity uses the v3 score_abstraction_validity (local ref)
#   * tier-aware reporting (core vs boundary vs corpus_gap)
# All other scorers/helpers are reused from base unchanged.
# --------------------------------------------------

def _test_id_of(description):
    """Extract the short test id, e.g. 'D3', from a description like 'D3: ...'."""
    return (description or "").split(":")[0].strip()


def run_test(client, test, verbose=True):
    test_id = str(uuid.uuid4())[:8]
    query, target = test["query"], test["target"]
    expected_domains = test.get("expected_domains", 2)
    cd_threshold = 0.60 if test["category"] == "G" else base.THRESHOLDS["cross_domain_retrieval"]
    tier = tier_of(_test_id_of(test.get("description", "")))

    if verbose:
        print(f"\n  [{test['category']}] ({tier}) {test['description']}")
        print(f"       Query: {query!r}")

    use_rewrite = test["category"] in ("D", "H") or test.get("rewrite", False)
    # Experiment toggle: FORCE_REWRITE=1 applies rewrite to ALL categories
    # (tests whether A2/E3 cascade misses are a query-alignment problem).
    if os.environ.get("FORCE_REWRITE", "").lower() in ("1", "true", "yes"):
        use_rewrite = True
    results = client.query_fused(query, top_k=10, rewrite=use_rewrite)

    mech_score, mech_note       = base.score_mechanism_accuracy(results, target)
    causal_score, causal_note   = base.score_causal_fidelity(results)
    abstraction_score, abs_note = score_abstraction_validity(results)          # v3 (local)
    cd_score, domain_counts, unique, cd_note = base.score_cross_domain_retrieval(
        results, target, expected_domains)

    failures = []
    if mech_score        < base.THRESHOLDS["mechanism_accuracy"]:    failures.append("mechanism_accuracy")
    if causal_score      < base.THRESHOLDS["causal_fidelity"]:       failures.append("causal_fidelity")
    if abstraction_score < base.THRESHOLDS["abstraction_validity"]:  failures.append("abstraction_invalid")
    if cd_score          < cd_threshold:                             failures.append("cross_domain_insufficient")

    compound     = len(failures) >= 2
    overall_pass = len(failures) == 0

    if verbose:
        status = "✓ PASS" if overall_pass else f"✗ FAIL [{', '.join(failures)}]"
        print(f"       {status}")
        print(f"       mech={mech_score:.2f} causal={causal_score:.2f} "
              f"abstraction={abstraction_score:.2f} cross_domain={cd_score:.2f} "
              f"({unique}/{expected_domains} domains)")
        if compound:
            print(f"       ⚠ COMPOUND FAILURE")

    return base.TestResult(
        test_id=test_id, category=test["category"],
        description=test["description"], query=query,
        mechanism_family_target=target,
        mechanism_accuracy_score=mech_score,
        causal_fidelity_score=causal_score,
        abstraction_validity_score=abstraction_score,
        ontology_stability_score=1.0,
        cross_domain_score=cd_score,
        failure_class=failures,
        failure_interaction_flag=compound,
        overall_pass=overall_pass,
        domains_retrieved=domain_counts,
        unique_domains=unique,
        expected_domains=expected_domains,
        p2_details=results[:5],
        notes=" | ".join([mech_note, causal_note, abs_note, cd_note]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--supabase-url", default=os.environ.get("SUPABASE_URL", ""))
    parser.add_argument("--supabase-key", default=os.environ.get("SUPABASE_SERVICE_KEY", ""))
    parser.add_argument("--categories", default="ABCDEFGH")
    parser.add_argument("--output", default="stress_results_v3")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    verbose = not args.quiet
    run_id = str(uuid.uuid4())[:12]
    timestamp = datetime.now(timezone.utc).isoformat()

    print(f"\n{'='*72}")
    print(f"  PUZZLE STRESS TEST v3 — Run {run_id}")
    print(f"  Server: {args.server} | Categories: {args.categories}")
    print(f"  v3 scorer: word-boundary abstraction validity + paper-level provenance")
    print(f"{'='*72}\n")

    client = base.PuzzleClient(args.server, args.supabase_url, args.supabase_key)
    if not client.health():
        print("⚠ Server not responding — continuing anyway\n")

    tests = [t for t in base.build_test_cases() if t["category"] in args.categories.upper()]
    print(f"Running {len(tests)} tests\n")

    results = []
    for i, test in enumerate(tests, 1):
        print(f"[{i}/{len(tests)}]", end=" ", flush=True)
        results.append(run_test(client, test, verbose=verbose))   # v3 local run_test
        time.sleep(0.2)

    ont_score, ont_note, ont_violations, family_dist = base.compute_ontology_stability(results)
    for r in results:
        r.ontology_stability_score = ont_score
    print(f"\nOntology: {ont_score:.3f} — {ont_note}")

    novel = [f for f in family_dist if f not in base.P3_VALID_FAMILIES]
    failure_breakdown = {}
    for r in results:
        for f in r.failure_class:
            failure_breakdown[f] = failure_breakdown.get(f, 0) + 1

    passed   = sum(1 for r in results if r.overall_pass)
    compound = sum(1 for r in results if r.failure_interaction_flag)

    def avg(attr):
        vals = [getattr(r, attr) for r in results]
        return round(sum(vals)/len(vals), 3) if vals else 0.0

    avg_scores = {
        "mechanism_accuracy":     avg("mechanism_accuracy_score"),
        "causal_fidelity":        avg("causal_fidelity_score"),
        "abstraction_validity":   avg("abstraction_validity_score"),
        "ontology_stability":     avg("ontology_stability_score"),
        "cross_domain_retrieval": avg("cross_domain_score"),
    }

    corpus_domains = set()
    for r in results:
        corpus_domains.update(r.domains_retrieved.keys())

    summary = base.RunSummary(
        run_id=run_id, timestamp=timestamp, server_url=args.server,
        total_tests=len(results), passed=passed, failed=len(results)-passed,
        compound_failures=compound, failure_breakdown=failure_breakdown,
        ontology_drift_detected=len(novel) > 0, novel_families=novel,
        avg_scores=avg_scores, global_family_distribution=family_dist,
        base_rate_violations=ont_violations, corpus_domains=list(corpus_domains),
    )

    base.print_report(results, summary)
    print_grounding_diagnostic(args.supabase_url, args.supabase_key)
    print_yield_diagnostic(args.supabase_url, args.supabase_key)
    base.save_results(results, summary, f"{args.output}_{run_id[:8]}")

    # ── v3 tier-aware headline (§3.3.3) ──────────────────────────────────────
    by_tier = {"core": [], "boundary": [], "corpus_gap": [], "retired": []}
    for r in results:
        t = tier_of(_test_id_of(r.description))
        by_tier.get(t, by_tier["core"]).append(r)
    core = by_tier["core"]
    core_pass = sum(1 for r in core if r.overall_pass)
    # "scored" = everything except retired non-targets (H7). Retired tests never
    # count toward pass/fail — they are deliberately not retrieval targets.
    scored = [r for r in results if tier_of(_test_id_of(r.description)) != "retired"]
    scored_pass = sum(1 for r in scored if r.overall_pass)
    print("\n" + "=" * 72)
    print("  TIERED RESULT (v3)")
    print(f"  CORE pass rate (headline): {core_pass}/{len(core)}")
    print(f"  overall (excl. retired):   {scored_pass}/{len(scored)}")
    print(f"  boundary (watch):   {[_test_id_of(r.description) for r in by_tier['boundary']]}")
    print(f"  corpus_gap (watch): {[_test_id_of(r.description) for r in by_tier['corpus_gap']]}")
    print(f"  retired (not scored): {[_test_id_of(r.description) for r in by_tier['retired']]}")
    print("=" * 72)

    sys.exit(0 if scored_pass == len(scored) else 1)


# --------------------------------------------------
# Grounding diagnostic (pass_1.grounding_flags, migration 009)
# --------------------------------------------------

def print_grounding_diagnostic(supabase_url, supabase_key):
    """Span-flag rate and relational-flag rate across pass_1, reported as two
    separate numbers (they measure different failure classes: absent spans vs
    present-but-unlinked relations). Handles both grounding_flags shapes:
    legacy flat {field: [spans]} rows (pre 2026-07-02, span flags only) and
    nested {"span": ..., "relational": ...} rows. Non-blocking diagnostic.
    Silently no-ops if creds/column absent. NOTE: the relational check's
    false-positive rate is unmeasured on day one — treat these as numbers to
    watch, not validated results (same discipline as verify_hook's
    connection_log)."""
    if not supabase_url or not supabase_key:
        return
    try:
        from supabase import create_client
        sb = create_client(supabase_url, supabase_key)
        total, span_flagged, rel_flagged, start, page = 0, 0, 0, 0, 1000
        while True:
            rows = sb.table("pass_1").select("grounding_flags") \
                .range(start, start + page - 1).execute().data
            if not rows:
                break
            for r in rows:
                total += 1
                gf = r.get("grounding_flags")
                if not gf:
                    continue
                if "span" in gf or "relational" in gf:   # nested shape
                    if gf.get("span"):
                        span_flagged += 1
                    if gf.get("relational"):
                        rel_flagged += 1
                else:                                     # legacy flat shape
                    span_flagged += 1
            if len(rows) < page:
                break
            start += page
        if total:
            print("\n" + "=" * 72)
            print("  GROUNDING DIAGNOSTIC (pass_1, migration 009)")
            print(f"  span-flag rate:       {span_flagged}/{total} = {span_flagged/total:.3f} "
                  f"(extractions with >=1 span absent from source)")
            print(f"  relational-flag rate: {rel_flagged}/{total} = {rel_flagged/total:.3f} "
                  f"(spans present but not dependency-linked to results predicate)")
            print("=" * 72)
    except Exception as e:
        print(f"  grounding diagnostic skipped: {e}")


# --------------------------------------------------
# Yield diagnostic (pass_1.reflection_used, migration 010)
# Spec: docs/decisions/MEASUREMENT_PLAN_extraction_changes_2026-07-03.md Task 1
# --------------------------------------------------

def print_yield_diagnostic(supabase_url, supabase_key):
    """Standing yield metric: backlog size, and of pass_1 rows, the
    first_attempt/reflection_used split (per migration-010 date, so past runs
    before the column existed show as first_attempt by definition — they
    have no reflection_used marker). succeeded/attempted per individual run
    is NOT derivable here — that count only exists in that run's own stdout
    summary (pass1.py's __main__ block), since failed papers never get a
    pass_1 row. This function reports what the DB alone can answer.
    Non-blocking diagnostic. Silently no-ops if creds/column absent."""
    if not supabase_url or not supabase_key:
        return
    try:
        from supabase import create_client
        sb = create_client(supabase_url, supabase_key)

        total_papers = sb.table("papers").select("paper_id", count="exact") \
            .limit(1).execute().count
        total_extracted, reflection_used_count, start, page = 0, 0, 0, 1000
        while True:
            rows = sb.table("pass_1").select("reflection_used") \
                .range(start, start + page - 1).execute().data
            if not rows:
                break
            for r in rows:
                total_extracted += 1
                if r.get("reflection_used"):
                    reflection_used_count += 1
            if len(rows) < page:
                break
            start += page

        backlog = total_papers - total_extracted
        first_attempt_count = total_extracted - reflection_used_count
        print("\n" + "=" * 72)
        print("  YIELD DIAGNOSTIC (pass_1, migration 010)")
        print(f"  papers: {total_papers}  extracted: {total_extracted}  "
              f"backlog: {backlog} (should trend down/flat, never up)")
        print(f"  extracted split: {first_attempt_count} first_attempt / "
              f"{reflection_used_count} reflection_used "
              f"(rows from before migration 010 count as first_attempt — "
              f"no marker exists for them)")
        print("=" * 72)
    except Exception as e:
        print(f"  yield diagnostic skipped: {e}")


# --------------------------------------------------
# Standalone E3 diagnostic
# --------------------------------------------------

def explain_abstraction(server_url, query, top_k=10, rewrite=False):
    # Default rewrite=False to MATCH how the suite runs non-D/H tests (e.g. E3).
    # The earlier diagnostic ran rewrite=True and showed clean, masking a real
    # violation on the unrewritten result set. Pass --rewrite to test the
    # rewritten path explicitly.
    client = PuzzleClient(server_url)
    if not client.health():
        print(f"✗ server not healthy at {server_url}")
        return
    print(f"Query: {query!r} (rewrite={rewrite})")
    results = client.query_fused(query, top_k=top_k, rewrite=rewrite)
    if not results:
        print("No results.")
        return
    score, note = score_abstraction_validity(results)
    print(f"\nabstraction_validity = {score}  →  {note}\n")
    viols = abstraction_violations(results)
    if not viols:
        print("No violations in top-5 neutral fields. If v2 reported 0.00 here, it "
              "was a substring/scope false positive — CHANGE B resolves it.")
        return
    print("Per-violation provenance (top-5 results):")
    print(f"{'paper_id':26} {'domain':16} {'type':20} {'term':18} {'field':22} value")
    print("-" * 120)
    for v in viols:
        print(f"{(v['paper_id'] or '?')[:26]:26} {v['domain'][:16]:16} "
              f"{v['type']:20} {v['term'][:18]:18} {v['field']:22} {v['value']}")


# --------------------------------------------------
# CLI
# --------------------------------------------------

if __name__ == "__main__":
    if "--explain-abstraction" in sys.argv:
        args = sys.argv[1:]
        server = None
        if "--server" in args:
            server = args[args.index("--server") + 1]
        # query = the last bare argument
        bare = [a for a in args if not a.startswith("--") and a != server]
        rewrite = "--rewrite" in args     # opt-in; default matches the suite (no rewrite for E3)
        if not server or not bare:
            print('Usage: python stress_test.py --explain-abstraction '
                  '--server <url> [--rewrite] "QUERY"')
            sys.exit(1)
        explain_abstraction(server, bare[-1], rewrite=rewrite)
        sys.exit(0)

    # Otherwise: run the full suite via the v3-local runner, which calls the v3
    # scorer by direct reference (no reliance on monkeypatch propagation).
    main()
