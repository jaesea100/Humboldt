"""
pass3_rephrase.py — non-destructive P3 rephrase tool (re-derive P3 for specific
paper IDs via --rephrase-ids). NOT in the main pipeline; pass3.py is the classifier.

This module is a thin OVERRIDE layer over pass3.py. It imports everything
from pass3 (phrase constants, PHRASE_MAP, DB helpers, the classifier, the
destructive rerun path) and changes only what the plan specifies:

  CHANGE A — domain-keyed ASR phrasing (§3.2.2).
    `adaptive_structural_response` (ASR) phrasing is made a deterministic
    function of `domain` — a hard fact in the `papers` table — instead of the
    LLM-chosen structural_principle, which the summary showed is unstable
    (psycholinguistics drifted 71→108 on a rerun). This removes the classifier
    variance that was scrambling within-family ASR vectors (W2/W6).
    NOTE: unlike the plan's sketch, neuroscience and psycholinguistics get
    DIFFERENT phrases (neural-plasticity vs cognitive-representational) —
    merging them would recreate the exact collapse the summary flagged.

  CHANGE B — `--rephrase-ids` / `--rephrase-family` (§3.2.3).
    Non-destructive: re-derives ONLY the phrase pair + canonical sentence +
    nulls vector_p3 for re-embedding. Keeps the stored LLM classification.
    No DeepSeek call ($0, idempotent). This is the safe everyday operation.
    The destructive path is renamed `--reclassify-*` so re-running the LLM is
    always an explicit, conscious choice.

  CHANGE D — ASR FAMILY_FALLBACK gap (§3.2.5) is closed: every ASR path now
    routes through asr_phrase(), so a structural-domain ASR paper can never land
    on the neural-plasticity fallback.

Cost: CHANGE A + B are 🟢 free/local (rephrase is deterministic, no API).
      --reclassify-* is 🔴 (DeepSeek per paper) — use deliberately.
"""

import sys
import pass3 as base
from pass3 import (
    supabase,
    build_canonical_sentence_p3,
    FAMILY_FALLBACK,
    INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE,
    INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL,
    INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH,
    INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT,
    INP_ENVIRONMENTAL, OUT_MORPHOLOGICAL,
)

# --------------------------------------------------
# PHRASE OVERRIDE (post-Phase-2 regression fix)
#
# Phase 2 rephrase moved the 92 structural ASR papers into a tight cluster
# (intra=0.9678) but positioned it adjacent to threshold_driven_failure query
# space, regressing A3 (1.00→0.60) and F2 (1.00→0.00): threshold queries
# ("stress intensity exceeds fracture toughness", "steel fractures under load")
# began pulling ASR papers. Root cause: the v2 phrase
#   INP_MECHANICAL_LOAD  = "progressive mechanical demand driving material property reorganization"
#   OUT_STIFFNESS_CHANGE = "load-driven reorganization of internal material architecture"
# reads as a load/failure EVENT, semantically close to threshold vocabulary.
#
# Fix: anchor structural ASR to the TIME-DEPENDENT ADAPTATION sense (gradual
# reorganization over repeated use) rather than the load-application sense.
# Threshold papers = abrupt event at a critical point; ASR papers = slow
# restructuring over time. These overrides shadow the pass3 imports above
# and are consumed by ASR_DOMAIN_PHRASES below (defined after this block).
#
# NOTE / residual risk: "cyclic loading" still shares the token "load/cyclic"
# with fatigue/cascade space (e.g. A1 "crack propagates ... under cyclic
# loading"). The dominant sentence semantics are adaptation, not propagation,
# so overlap should be small — but verify with measure_asr_separation.py
# (separation should stay >0.07) AND the A1 score after re-embedding. If A1
# regresses or separation drops toward 0.01, drop "cyclic" and try
# "sustained mechanical use inducing time-dependent internal restructuring".
# --------------------------------------------------

INP_MECHANICAL_LOAD = "sustained cyclic loading inducing time-dependent internal restructuring"
OUT_STIFFNESS_CHANGE = "gradual reconfiguration of material microstructure through repeated use"

# --------------------------------------------------
# CHANGE A — domain-keyed ASR phrasing
#
# Each domain maps to ONE deterministic ASR phrase pair. Keying on domain (a DB
# fact) rather than on the LLM-chosen structural_principle removes the variance
# that made within-family ASR similarity random. Phrases are kept distinct
# across domains so neuroscience ≠ psycholinguistics ≠ materials etc.
# --------------------------------------------------

ASR_DOMAIN_PHRASES = {
    # structural / mechanical — material property reorganization under load
    "geophysics":             (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    "materials_science":      (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    "mechanical_engineering": (INP_MECHANICAL_LOAD, OUT_STIFFNESS_CHANGE),
    # cognitive / linguistic — exposure-driven representational convergence
    "psycholinguistics":      (INP_EXPOSURE_DRIVEN, OUT_REPRESENTATIONAL),
    # neural plasticity — activity-driven connection strengthening
    "neuroscience":           (INP_ACTIVITY_DRIVEN, OUT_SYNAPTIC_STRENGTH),
    # immunological — signal-threshold phenotype reconfiguration
    "immunology":             (INP_SIGNAL_THRESHOLD, OUT_PHENOTYPE_SHIFT),
    # ecological — selection-driven morphological reconfiguration
    "ecology":                (INP_ENVIRONMENTAL, OUT_MORPHOLOGICAL),
}


def asr_phrase(domain):
    """Domain-keyed ASR phrase. Falls back to the family default if domain is
    unknown — but the fallback is now the ASR family default, never a stray
    neural pair on a structural paper (CHANGE D)."""
    if domain in ASR_DOMAIN_PHRASES:
        return ASR_DOMAIN_PHRASES[domain]
    return FAMILY_FALLBACK["adaptive_structural_response"]


# --------------------------------------------------
# BANNED-WORD PHRASE REMAP (post-Phase-2 E3 fix)
#
# pass3's INP_TROPHIC = "progressive stress accumulation across trophic
# levels". "trophic" is in the harness BANNED_DOMAIN_WORDS, so EVERY paper
# assigned this phrase fails abstraction validity — E3's entire top-5 carried it
# (~71 papers corpus-wide). It is the ONLY banned word in any phrase constant
# (verified by scan). Fixing by VALUE here cleans it wherever it appears — any
# PHRASE_MAP key, any family, the destructive reclassify path, and the
# non-destructive rephrase path — WITHOUT editing pass3.py (originals stay
# untouched, per project convention). Rephrasing the affected families
# regenerates their canonical_sentence_p3 with the clean phrase.
# --------------------------------------------------
# v2 of the clean replacement. The first replacement ("progressive stress
# accumulation through interconnected system levels") removed the banned word but
# used "stress"/"accumulation" — threshold-adjacent vocabulary — which pushed the
# ~25 ecology cascade papers toward threshold space and regressed A2 (trophic
# cascade query) to 0.00. This phrasing is unambiguous CASCADE language
# (perturbation → amplifies → progressively → pathways) with no banned words and
# no "stress"/"threshold"/"accumulation" tokens, keeping these papers in cascade
# space. Remap is keyed on the ORIGINAL pass3 phrase, so rephrasing the
# affected papers regenerates them straight to this value.
INP_TROPHIC_CLEAN = "small perturbation amplifies progressively through interconnected pathways"
BANNED_PHRASE_REMAP = {
    "progressive stress accumulation across trophic levels": INP_TROPHIC_CLEAN,
}


def _clean_phrase(p):
    return BANNED_PHRASE_REMAP.get(p, p)


def get_phrase_pair(mechanism_family, structural_principle, system_dynamics, domain=None):
    """
    v3 override. ASR is routed purely by domain (stable). Every other family
    delegates to the unchanged pass3 lookup (PHRASE_MAP → FAMILY_FALLBACK).
    All returns pass through _clean_phrase() to strip the banned 'trophic' phrase.
    """
    if mechanism_family == "adaptive_structural_response" and domain:
        inp, out = asr_phrase(domain)
    else:
        # Non-ASR: identical behavior to pass3 (use the original, pre-patch fn).
        inp, out = _BASE_GET_PHRASE_PAIR(mechanism_family, structural_principle, system_dynamics, domain=domain)
    return (_clean_phrase(inp), _clean_phrase(out))


# Capture the original before monkeypatching, so delegation above doesn't recurse.
_BASE_GET_PHRASE_PAIR = base.get_phrase_pair

# Monkeypatch base so that base.process_paper (used by the destructive
# reclassify path) also uses the v3 phrasing. v3 is the intended successor, so
# this is deliberate, not accidental.
base.get_phrase_pair = get_phrase_pair


# --------------------------------------------------
# CHANGE B — non-destructive rephrase
# --------------------------------------------------

def _fetch_pass3(paper_ids):
    rows = []
    for i in range(0, len(paper_ids), 100):
        chunk = paper_ids[i:i + 100]
        rows.extend(
            supabase.table("pass_3")
            .select("paper_id, mechanism_family, structural_principle, system_dynamics")
            .in_("paper_id", chunk).execute().data
        )
    return rows


def _fetch_domains(paper_ids):
    dmap = {}
    for i in range(0, len(paper_ids), 100):
        chunk = paper_ids[i:i + 100]
        for r in supabase.table("papers").select("paper_id, domain").in_("paper_id", chunk).execute().data:
            dmap[r["paper_id"]] = r.get("domain", "unknown")
    return dmap


def rephrase_by_ids(paper_ids):
    """
    NON-DESTRUCTIVE. Re-derives domain_neutral_input/output + canonical_sentence_p3
    from the EXISTING stored labels, updates pass_3 in place, and nulls vector_p3
    so embed_p3.py --ids re-embeds only these papers. No LLM, no reclassification.
    """
    p3_rows = _fetch_pass3(paper_ids)
    found = {r["paper_id"] for r in p3_rows}
    missing = [pid for pid in paper_ids if pid not in found]
    if missing:
        print(f"⚠ {len(missing)} id(s) have no pass_3 row — cannot rephrase what isn't "
              f"classified. Use --reclassify-ids for those. Missing: {missing[:5]}"
              f"{' ...' if len(missing) > 5 else ''}")

    domains = _fetch_domains([r["paper_id"] for r in p3_rows])

    updated, failed = 0, []
    for r in p3_rows:
        pid = r["paper_id"]
        try:
            family    = r["mechanism_family"]
            principle = r.get("structural_principle")
            dynamics  = r.get("system_dynamics")
            domain    = domains.get(pid, "unknown")
            inp, out  = get_phrase_pair(family, principle, dynamics, domain=domain)
            data = {
                "mechanism_family":      family,
                "structural_principle":  principle,
                "system_dynamics":       dynamics,
                "domain_neutral_input":  inp,
                "domain_neutral_output": out,
            }
            canonical = build_canonical_sentence_p3(data)
            supabase.table("pass_3").update({
                "domain_neutral_input":  inp,
                "domain_neutral_output": out,
                "canonical_sentence_p3": canonical,
            }).eq("paper_id", pid).execute()
            # null vector_p3 so re-embedding picks it up
            supabase.table("embeddings").update({"vector_p3": None}).eq("paper_id", pid).execute()
            updated += 1
            print(f"  ✓ rephrased {pid[:40]} [{domain}] {family} → {out[:40]}")
        except Exception as e:
            failed.append(pid)
            print(f"  ✗ {pid[:40]} — {e}")

    print(f"\nRephrase complete — {updated} updated, {len(failed)} failed, "
          f"{len(missing)} missing.\nNext: python embed_p3.py --ids <id...>  (or: python embed_p2.py --p3)")
    return updated, failed


def _paginate_ids(table, eq=None):
    """Paginated id fetch — PostgREST caps a single .execute() at 1000 rows.
    cascading_amplification / threshold_driven_failure exceed 1000, so an
    un-paginated .eq().execute() silently rephrases only the first 1000."""
    rows, off = [], 0
    while True:
        q = supabase.table(table).select("paper_id")
        if eq:
            q = q.eq(eq[0], eq[1])
        batch = q.range(off, off + 999).execute().data
        rows.extend(batch)
        if len(batch) < 1000:
            break
        off += 1000
    return [r["paper_id"] for r in rows]


def rephrase_by_family(family):
    if family not in base.VALID_MECHANISM_FAMILIES:
        print(f"Unknown family: {family}")
        return
    ids = _paginate_ids("pass_3", eq=("mechanism_family", family))
    print(f"Found {len(ids)} papers with mechanism_family={family} to rephrase")
    if ids:
        rephrase_by_ids(ids)


# --------------------------------------------------
# CLI
# --------------------------------------------------

USAGE = """pass3_rephrase.py — usage:

  Non-destructive (🟢 free, no LLM):
    python pass3_rephrase.py --rephrase-ids <id1> <id2> ...
    python pass3_rephrase.py --rephrase-family adaptive_structural_response

  Destructive — re-runs the DeepSeek classifier (🔴 costs API $):
    python pass3_rephrase.py --reclassify-ids <id1> <id2> ...
    python pass3_rephrase.py --reclassify-family <family>

  Process unprocessed pass_2 papers (🔴):
    python pass3_rephrase.py --process

Deprecated aliases (map to --reclassify-*, kept for muscle memory):
    --rerun-ids, --rerun-family
"""


def _process_unprocessed():
    """Mirror of pass3 main loop, using v3 phrasing via the monkeypatch."""
    from collections import Counter
    import time
    rows = base.get_unprocessed()
    print(f"Found {len(rows)} papers to process\n")
    batch, failed_ids, counter, n = [], [], Counter(), 0
    for i, row in enumerate(rows):
        print(f"[{i+1}/{len(rows)}] [{row.get('domain','?')}] {row.get('title','')[:60]}")
        result = base.process_paper(row)   # uses v3 get_phrase_pair (patched)
        if result:
            batch.append(result); counter[result["mechanism_family"]] += 1; n += 1
            print(f"  ✓ {result['mechanism_family']} | {result['system_dynamics']}")
        else:
            failed_ids.append(row["paper_id"])
        if len(batch) >= 50:
            supabase.table("pass_3").insert(batch).execute(); print(f"\n  Inserted {len(batch)}"); batch = []
        if n and n % 100 == 0:
            base.log_distribution(counter, n, auto_rerun=False)
        time.sleep(1)
    if batch:
        supabase.table("pass_3").insert(batch).execute(); print(f"\n  Inserted final {len(batch)}")
    print(f"\nPass 3 complete — {n} ok, {len(failed_ids)} failed")
    base.log_distribution(counter, n, auto_rerun=False)
    print("Next: python embed_p2.py --p3")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE); sys.exit(0)

    cmd = sys.argv[1]
    rest = sys.argv[2:]

    if cmd == "--rephrase-ids":
        if not rest: print(USAGE)
        else: rephrase_by_ids(rest)
    elif cmd == "--rephrase-family":
        if not rest: print(USAGE)
        else: rephrase_by_family(rest[0])
    elif cmd in ("--reclassify-ids", "--rerun-ids"):
        if cmd == "--rerun-ids":
            print("⚠ --rerun-ids is deprecated and DESTRUCTIVE (re-runs the LLM). "
                  "Use --rephrase-ids for phrase-only refresh, or --reclassify-ids to be explicit.")
        if not rest: print(USAGE)
        else: base.rerun_by_ids(rest)
    elif cmd in ("--reclassify-family", "--rerun-family"):
        if cmd == "--rerun-family":
            print("⚠ --rerun-family is deprecated and DESTRUCTIVE. Use --reclassify-family.")
        if not rest: print(USAGE)
        else: base.rerun_by_family(rest[0])
    elif cmd == "--process":
        _process_unprocessed()
    else:
        print(USAGE)
    sys.exit(0)
