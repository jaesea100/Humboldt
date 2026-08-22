import os
import sys
import json
import time
import argparse
from datetime import datetime, timezone
from supabase import create_client
from dotenv import load_dotenv
from openai import OpenAI
from grounding_check import grounding_check, relation_grounding_check  # 2026-07-02: non-blocking grounding
from pass1_schema import PASS1_SCHEMA, PASS1_PROMPT_VERSION
from deepseek_cost import CostMeter

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    timeout=60.0,
    max_retries=2
)

# --------------------------------------------------
# PROMPT
# Per v4 roadmap: role first, critical constraint second,
# primary fields before secondary, limitations last with warning.
# claims field removed — duplicates results in most abstracts.
# Temperature 0.0 — faithful extraction must be deterministic.
#
# Rule source of truth: PASS1_SCHEMA in pass1_schema.py. This prompt is
# hand-written prose over those rules; is_valid_extraction() reads its
# thresholds from the same schema. test_pass1_schema.py asserts the two
# stay in agreement. Bump PASS1_PROMPT_VERSION on any wording change here.
# --------------------------------------------------

PROMPT = """You extract structured information from academic paper abstracts. Extract only what is explicitly written. Do not interpret, infer, or expand beyond the text.

CRITICAL: Every field must come directly from the abstract text. If a field cannot be found in the abstract, return exactly the string: none stated

PRIMARY FIELDS — Extract these with the highest fidelity. Pass 2 depends on them.

results:
Work in two steps, inside this single response.

STEP 1 — locate. Read the abstract as a sequence of sentences, in order. For each sentence, silently consider its role: is it background, an aim or question, a description of method, a statement that an analysis/comparison was performed, or a statement of what was actually found? Identify which sentence(s), if any, state a FINDING — something measured, observed, concluded, or shown to be true. A finding states an OUTCOME, and the outcome may be qualitative: "we show that X is compatible with Y", "X plays a major role, as borne out by our results", "the approach reduces Z" are all FINDINGs even with no number, because they state what was found. The bar is an outcome, not a measurement. A sentence that only asks a question is not a finding (QUESTION_OR_AIM). A sentence that only says an analysis/comparison was performed, or that "results are presented/discussed", WITHOUT stating what the analysis actually showed, is not a finding (PROCEDURAL_NO_OUTCOME). When a sentence both describes an analysis AND states its outcome ("we analyze X and show that Y"), it IS a FINDING — the presence of a stated outcome wins. Sentence position matters: findings usually appear after aims and methods, but rely on the sentence's content, not position alone.

STEP 2 — extract. If a FINDING sentence exists, extract the single most important finding from it. Must be a finding — something that was measured or observed to be true. Must NOT be a goal, a method, or a description of what was studied. One sentence only. If multiple findings are reported, extract the one most directly related to structural, mechanical, or system-level behavior. The sentence must include what changed or was measured, under what condition, and to what degree or outcome — not just a direction or fragment. If no sentence in the abstract states a finding, say so via the role and confidence fields — do NOT turn an aim, question, or performed-analysis statement into a finding.

Return results as an object with exactly these four keys:
- "finding": the extracted finding sentence, or "none stated" if no FINDING sentence exists
- "source_span": the abstract sentence(s) the finding was drawn from, copied verbatim or near-verbatim — this text must actually appear in the abstract
- "role": the role of that source sentence — one of FINDING, QUESTION_OR_AIM, PROCEDURAL_NO_OUTCOME, METHOD_DESCRIPTION, BACKGROUND
- "confidence": HIGH if the source sentence unambiguously states the finding with its outcome; LOW if you are at all unsure the source states this as a settled result. LOW is a legitimate, acceptable answer — an honest LOW is always better than a confident guess.

Examples:

Abstract sentence: "What effects do these metrics exert on user behavior? Do these effects vary among users?"
Wrong: ("finding": "Metrics exert significant effects on user behavior, varying among users.") — the abstract asks these as questions and never answers them.
Right: ("finding": "none stated", "source_span": "What effects do these metrics exert on user behavior? Do these effects vary among users?", "role": "QUESTION_OR_AIM", "confidence": "HIGH")

Abstract sentence: "Comparisons are drawn between solution behaviour on growing domains and the behaviour of self-replicating patterns."
Wrong: ("finding": "Solution behaviour on growing domains differs from self-replicating patterns.") — the abstract says a comparison was made, never what it found; the direction "differs from" is invented.
Right: ("finding": "none stated", "source_span": "Comparisons are drawn between solution behaviour on growing domains and the behaviour of self-replicating patterns.", "role": "PROCEDURAL_NO_OUTCOME", "confidence": "HIGH")

Abstract sentence: "The fatigue limit of 316L stainless steel was determined to be 146.45 MPa under constant-amplitude cyclic loading."
Right: ("finding": "The fatigue limit of 316L stainless steel was determined to be 146.45 MPa under constant-amplitude cyclic loading.", "source_span": same sentence, "role": "FINDING", "confidence": "HIGH")

Abstract sentence: "We analyze the security performance of the proposed schemes, and show that they can be seamlessly interoperative with the existing IEEE 802.15.4 standard."
Right: ("finding": "The proposed schemes are seamlessly interoperative with the existing IEEE 802.15.4 standard.", "role": "FINDING", "confidence": "HIGH") — the sentence states an outcome ("show that they can be seamlessly interoperative"), so it is a FINDING even though it also names the analysis.

Abstract sentence: "Realizing that tweet content would play a major role in the information propagation dynamics (as borne out by the empirical results reported in this paper), we designed our system accordingly."
Right: ("finding": "Tweet content plays a major role in information propagation dynamics.", "role": "FINDING", "confidence": "HIGH") — "as borne out by the empirical results reported in this paper" states this as a settled result.

Wrong: "The study aims to investigate fatigue behavior of steel." — this is a goal, not a finding
Wrong: "Stiffness increased." — this is a fragment with no condition or measurement
Right (ecology): "Predator removal caused cascading trophic effects resulting in a 40% increase in vegetation biomass over three years."

Abstract sentence: "There is a deep and useful connection between statistical mechanics and multivariate or combinatorial optimization, and a detailed analogy with annealing in solids provides a framework for optimization of the properties of very large and complex systems."
Right: ("finding": "There is a connection between statistical mechanics and combinatorial optimization; annealing in solids provides a framework for optimizing very large, complex systems.", "source_span": "There is a deep and useful connection between statistical mechanics and multivariate or combinatorial optimization, and a detailed analogy with annealing in solids provides a framework for optimization of the properties of very large and complex systems.", "role": "FINDING", "confidence": "HIGH") — the sentence ASSERTS a specific correspondence/relationship as something the paper establishes ("there is a connection between X and Y", "X provides a framework for Y"). An asserted correspondence or established relationship — and equally a specific result the paper states it derives ("a necessary and sufficient condition is derived for X", "expressions for the X-Y relationship are derived") — is itself a stated OUTCOME and IS a FINDING, even with no measured quantity. Distinguish carefully from PROCEDURAL_NO_OUTCOME: a sentence that only says work was performed or shown on examples ("comparisons are drawn between X and Y", "the method is demonstrated on several examples", "numerical results are presented", "we present a method", "an approach is proposed") states that an activity occurred, NOT what was established — those remain non-findings. Do not invent a relationship the sentence does not assert.

methods:
The primary technique used to produce the results. Describe the specific technique in one sentence — do not just name the category. Naming the category alone ("experimental testing", "computational simulation") is not sufficient. Name what was actually done.
Wrong: "Experimental testing was used." — category label, not a technique description
Right: "Three-dimensional finite element simulation was used to model crack propagation under cyclic loading conditions."
Choose from these categories to guide your description: experimental testing, computational simulation, analytical derivation, or observational study. One sentence maximum.

SECONDARY FIELDS

key_entities:
The primary physical object, material, structure, population, or system the paper studies. One noun phrase only. Not the measurement instrument. Not the researcher. Not the application domain. The thing being tested, modeled, or observed.
Examples: "high-strength steel bolts", "graphene monolayer", "equine superficial digital flexor tendon", "predator-prey food web"

context:
The specific physical phenomenon, engineering problem, or system dynamic the paper addresses. Not the research field name. Not the application area. The phenomenon itself.
Examples: "fatigue crack propagation", "size-dependent elasticity", "trophic cascade dynamics", "load distribution in hierarchical structures"

--------------------------------------------------
CONSTRAINED FIELD — Different rules apply here.
--------------------------------------------------

limitations:
Constraints on the validity of the results that the authors explicitly state in the abstract. Must be paraphrased directly from what is written — do not infer limitations that are not stated. Do not expand or add limitations based on common knowledge about the method.
If no limitation is stated by the authors in the abstract, return exactly: none stated
Wrong: inferring "results may not generalise to other materials" when the authors did not say this
Right: paraphrasing "results are limited to uniaxial loading conditions" if the authors stated this

--------------------------------------------------
FORMAT RULES
--------------------------------------------------

Return ONLY a JSON object with these exact five keys. No markdown. No explanation. No extra keys. Begin your response with the { character. Do not write anything before {.
{
  "results": {"finding": "...", "source_span": "...", "role": "...", "confidence": "..."},
  "methods": "...",
  "key_entities": "...",
  "context": "...",
  "limitations": "..."
}

Abstract:
{abstract}"""

RETRY_PROMPT = """Extract structured information from this abstract. Return only a JSON object with exactly these five keys: results, methods, key_entities, context, limitations. The results value must itself be an object with four keys: finding (the single most important finding reported, or "none stated"), source_span (the abstract sentence it came from), role (one of FINDING, QUESTION_OR_AIM, PROCEDURAL_NO_OUTCOME, METHOD_DESCRIPTION, BACKGROUND), confidence (HIGH or LOW). The other four values are plain strings. If a field cannot be found, use: none stated. No markdown, no explanation.

Abstract:
{abstract}"""


def build_reflection_prompt(abstract, prior_data, field, reason, schema_entry):
    """One-shot correction prompt (SCOPE-style reflection, one retry max).
    Shown only the field that failed, the schema's description/good_example
    for that field, and why the prior attempt was rejected."""
    prior = prior_data.get(field, "")
    if field == "results":
        # results is an object (role-eligibility gate, v6) — the correction must
        # come back in the same {finding, source_span, role, confidence} shape.
        prior_str = json.dumps(prior) if isinstance(prior, dict) else str(prior)
        return f"""Your previous extraction for the "results" field was rejected: {reason}

Rule for this field: {schema_entry['description']}
Example of a correct finding: {schema_entry.get('good_example', 'N/A')}

Only a sentence whose role is FINDING — one that states what was actually measured,
observed, or shown, even qualitatively — is eligible. If no sentence in the abstract
states a finding, return "none stated" as the finding with the true role of the
closest sentence; do NOT turn an aim, question, or performed-analysis statement into
a finding. Set confidence to LOW if you are at all unsure — an honest LOW is always
better than a confident guess.

Your previous answer: {prior_str}

Re-extract ONLY the "results" field from this abstract, correcting the issue above. Return
a JSON object with exactly this one key, whose value is an object with exactly these four keys:
{{"results": {{"finding": "...", "source_span": "...", "role": "...", "confidence": "..."}}}}
role must be one of FINDING, QUESTION_OR_AIM, PROCEDURAL_NO_OUTCOME, METHOD_DESCRIPTION,
BACKGROUND. confidence must be HIGH or LOW.

Abstract:
{abstract}"""
    return f"""Your previous extraction for the "{field}" field was rejected: {reason}

Rule for this field: {schema_entry['description']}
Example of a correct answer: {schema_entry.get('good_example', 'N/A')}

Your previous answer: "{prior}"

Re-extract ONLY the "{field}" field from this abstract, correcting the issue above. Return
a JSON object with exactly this one key: {{"{field}": "..."}}

Abstract:
{abstract}"""

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_json(text):
    text = text.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()
    # Find first { in case model returns text before the JSON object
    brace_idx = text.find("{")
    if brace_idx > 0:
        text = text[brace_idx:]
    # Remove curly braces embedded inside string values — these break json.loads
    # when the model generates LaTeX or formula notation inside a field value.
    # Strategy: find the outer { } of the JSON object and only clean inside strings.
    # Simple approach: replace any { or } that appears after the first opening brace
    # but is not the outer structural braces of the JSON object itself.
    # We do this by parsing character by character tracking string context.
    result = []
    in_string = False
    escape_next = False
    depth = 0
    for i, ch in enumerate(text):
        if escape_next:
            result.append(ch)
            escape_next = False
            continue
        if ch == '\\' and in_string:
            result.append(ch)
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            result.append(ch)
            continue
        if in_string and ch == '{':
            result.append('(')
            continue
        if in_string and ch == '}':
            result.append(')')
            continue
        if not in_string:
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
        result.append(ch)
    return ''.join(result).strip()

def coerce_to_str(value):
    """
    Handles cases where the model returns a list instead of a string.
    The retry prompt is less constrained and DeepSeek sometimes returns
    key_entities or context as a JSON array. Join lists into a string.
    """
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if value is None:
        return ""
    return str(value)

def sanitize_abstract(text):
    """
    Removes characters that cause JSON parse failures when the model
    includes them in output fields. Curly braces from LaTeX math notation
    and special Unicode characters are the primary culprits.
    The model echoes abstract content into JSON values, and if the abstract
    contains { or } the resulting JSON becomes unparseable.
    """
    if not text:
        return text
    # Remove curly braces — LaTeX math, chemical formulas
    text = text.replace("{", "(").replace("}", ")")
    # Remove other problematic characters
    text = text.replace("\\", " ")
    return text

def is_valid_extraction(data):
    """
    Validates that the extraction is usable before inserting.
    Thresholds and reject values come from PASS1_SCHEMA (pass1_schema.py),
    the single source of truth shared with the prompt: results min_length
    enforces a real finding with condition and outcome, not a fragment;
    methods min_length enforces a technique description, not a category label.
    Returns (valid, reason, failing_field) so the reflection retry can
    target the specific field that was rejected.
    """
    # results may be the v6 object {finding, source_span, role, confidence} or a
    # legacy plain string (RETRY_PROMPT fallback / old rows). The role-eligibility
    # gate (DRAFT_pass1_role_eligibility_prompt_2026-07-03.md §4, v2) only fires
    # on the object shape; the string checks below apply to both.
    results_raw = data.get("results", "")
    if isinstance(results_raw, dict):
        role = coerce_to_str(results_raw.get("role", "")).strip().upper()
        confidence = coerce_to_str(results_raw.get("confidence", "")).strip().upper()
        results = coerce_to_str(results_raw.get("finding", "")).strip()
        if role and role != "FINDING":
            reason = {
                "QUESTION_OR_AIM": "source sentence poses a question, not a finding",
                "PROCEDURAL_NO_OUTCOME": "source sentence describes an action with no stated outcome",
            }.get(role, "source sentence is not a stated finding")
            return False, reason, "results"
        if confidence == "LOW":
            return False, "model flagged its own extraction as low-confidence", "results"
    else:
        results = coerce_to_str(results_raw).strip()
    methods = coerce_to_str(data.get("methods", "")).strip()

    if not results or results.lower() in PASS1_SCHEMA["results"]["reject_values"]:
        return False, "results field empty or none stated", "results"
    if not methods or methods.lower() in PASS1_SCHEMA["methods"]["reject_values"]:
        return False, "methods field empty or none stated", "methods"
    if len(results) < PASS1_SCHEMA["results"]["min_length"]:
        return False, f"results too short ({len(results)} chars) — likely a fragment or goal, not a finding", "results"
    if len(methods) < PASS1_SCHEMA["methods"]["min_length"]:
        return False, f"methods too short ({len(methods)} chars) — likely a category label, not a technique description", "methods"
    return True, None, None

def log_pass1_rejection(paper, reason, field, data, pre_role=None, pre_reason=None,
                         reflection_attempted=False):
    """Non-blocking rejection log (migration 011_add_pass1_rejection_log.sql).

    Persists WHY a paper never gets a pass_1 row. Before this, is_valid_extraction's
    reason was only printed to stdout and discarded, so nobody could measure the real
    size/shape of extraction losses. That mattered concretely: a production query
    (papers LEFT JOIN pass_1) found 27-38% of papers in the four low-purity domains
    (economics, structural_mechanics, materials_science, mechanical_engineering) have
    no pass_1 row and it isn't a backlog, and a hand sample suggested a real share are
    legitimate framework/methodology papers rejected under a rubric tuned for empirical
    single-finding abstracts. See docs/decisions/IMPLEMENTATION_PLAN_pass1_rejection_logging_2026-07-07.md.

    Never raises — a logging failure must not break ingestion (same non-blocking
    contract as grounding_check/relation_grounding_check above).
    """
    try:
        results_raw = data.get("results", "") if data else ""
        role = confidence = source_span = finding_text = None
        if isinstance(results_raw, dict):
            role = coerce_to_str(results_raw.get("role", "")).strip().upper() or None
            confidence = coerce_to_str(results_raw.get("confidence", "")).strip().upper() or None
            source_span = coerce_to_str(results_raw.get("source_span", "")).strip() or None
            finding_text = coerce_to_str(results_raw.get("finding", "")).strip() or None
        elif results_raw:
            finding_text = coerce_to_str(results_raw).strip() or None
        supabase.table("pass1_rejection_log").insert({
            "paper_id": paper.get("paper_id") if paper else None,
            "domain": paper.get("domain") if paper else None,
            "title": (paper.get("title", "") if paper else "")[:300],
            "reason": reason,
            "field": field,
            "role": role,
            "confidence": confidence,
            "source_span": source_span,
            "finding_text": finding_text,
            "pre_reflection_role": pre_role,
            "pre_reflection_reason": pre_reason,
            "reflection_attempted": reflection_attempted,
            "prompt_version": PASS1_PROMPT_VERSION,
        }).execute()
    except Exception as e:
        print(f"  (rejection log failed, non-blocking: {e})")


def fetch_all(table, select):
    rows = []
    offset = 0
    while True:
        batch = supabase.table(table)\
            .select(select)\
            .range(offset, offset + 999)\
            .execute()
        rows.extend(batch.data)
        if len(batch.data) < 1000:
            break
        offset += 1000
    return rows

def get_unprocessed():
    all_papers = fetch_all("papers", "paper_id, title, abstract, domain")
    processed = fetch_all("pass_1", "paper_id")
    processed_ids = {r["paper_id"] for r in processed}
    return [p for p in all_papers if p["paper_id"] not in processed_ids]

# --------------------------------------------------
# PROCESS FUNCTION
# --------------------------------------------------

# Reflection-retry counters, reported in the __main__ run summary — the
# cheapest way to learn whether the retry earns its keep. Report, don't assume.
reflection_stats = {
    "reflection_attempted": 0,
    "reflection_recovered": 0,
    "reflection_still_failed": 0,
    "reflection_latency_s": 0.0,          # Task 5: wall-clock spent in reflection calls only
    "reflection_prompt_tokens": 0,        # Task 5: input tokens spent in reflection calls only
    "reflection_completion_tokens": 0,    # Task 5: output tokens spent in reflection calls only
}

# DeepSeek deepseek-chat (V4-Flash) cache-miss pricing as of 2026-07-03, per
# https://api-docs.deepseek.com/quick_start/pricing — used only to report an
# order-of-magnitude $/paper figure, not billed cost (actual cache-hit rate
# on the reflection prompt's shared abstract text is unknown).
_DEEPSEEK_INPUT_USD_PER_M = 0.14
_DEEPSEEK_OUTPUT_USD_PER_M = 0.28

# Measured cache-aware cost across ALL pass_1 DeepSeek calls (extraction, parse-retry,
# reflection) — the real billed cost, not the reflection-only estimate above.
cost_meter = CostMeter()

def process_paper(paper):
    paper_id = paper["paper_id"]
    title = paper.get("title", "")
    abstract = paper.get("abstract", "")

    if not abstract:
        print(f"  ✗ No abstract: {title[:60]}")
        return False

    # Sanitize abstract — remove characters that cause JSON parse failures
    # when the model echoes abstract content into output field values
    abstract = sanitize_abstract(abstract)

    # Main extraction pass
    reflection_used = False
    reflection_prompt_tokens = 0
    reflection_completion_tokens = 0
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": PROMPT.replace("{abstract}", abstract)}],
            temperature=0.0
        )
        cost_meter.record(response)
        raw = response.choices[0].message.content
        data = json.loads(clean_json(raw))

    except Exception as e:
        # Retry with simplified prompt on parse failure
        print(f"  ↻ Parse failed, retrying: {title[:50]} — {e}")
        time.sleep(1)
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": RETRY_PROMPT.replace("{abstract}", abstract)}],
                temperature=0.0
            )
            cost_meter.record(response)
            raw = response.choices[0].message.content
            data = json.loads(clean_json(raw))
        except Exception as e2:
            print(f"  ✗ Retry failed: {title[:60]} — {e2}")
            log_pass1_rejection(paper, f"json_parse_failed: {e2}", None, None)
            return False

    # Validate before inserting. On content-validation failure (distinct from
    # the parse-failure RETRY_PROMPT path above), attempt exactly one targeted
    # reflection retry on the failing field (SCOPE-style, capped at one).
    valid, reason, field = is_valid_extraction(data)
    if not valid:
        # Capture the pre-reflection verdict for the rejection log (migration 011) —
        # lets us see whether reflection changed the role/reason, or just re-produced
        # the same rejection with different wording.
        pre_reflection_reason = reason
        pre_reflection_role = None
        _pre_results_raw = data.get("results", "")
        if isinstance(_pre_results_raw, dict):
            pre_reflection_role = coerce_to_str(_pre_results_raw.get("role", "")).strip().upper() or None
        reflection_stats["reflection_attempted"] += 1
        print(f"  ↻ Validation failed ({reason}), reflection retry on '{field}': {title[:50]}")
        t_reflect_start = time.monotonic()
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": build_reflection_prompt(
                    abstract, data, field, reason, PASS1_SCHEMA[field])}],
                temperature=0.0
            )
            cost_meter.record(response)
            corrected = json.loads(clean_json(response.choices[0].message.content))
            data[field] = corrected.get(field, data.get(field))
            usage = getattr(response, "usage", None)
            reflection_prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            reflection_completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        except Exception as e:
            print(f"  ✗ Reflection call failed: {e}")
            reflection_prompt_tokens = reflection_completion_tokens = 0
        reflection_stats["reflection_latency_s"] += time.monotonic() - t_reflect_start
        reflection_stats["reflection_prompt_tokens"] += reflection_prompt_tokens
        reflection_stats["reflection_completion_tokens"] += reflection_completion_tokens
        valid, reason, field = is_valid_extraction(data)
        if not valid:
            reflection_stats["reflection_still_failed"] += 1
            print(f"  ✗ Validation failed after reflection ({reason}): {title[:60]}")
            log_pass1_rejection(paper, reason, field, data,
                                 pre_role=pre_reflection_role, pre_reason=pre_reflection_reason,
                                 reflection_attempted=True)
            return False
        reflection_stats["reflection_recovered"] += 1
        reflection_used = True

    # Normalise limitations — ensure "none stated" is consistent
    limitations = data.get("limitations", "").strip()
    if not limitations:
        limitations = "none stated"

    # v6 role-eligibility gate: results arrives as {finding, source_span, role,
    # confidence}. The stored pass_1.results stays a STRING (the finding), so
    # pass2/pass3/grounding_check/frontend are untouched; the eligibility
    # metadata rides along in grounding_flags (no migration needed).
    results_raw = data.get("results", "")
    if isinstance(results_raw, dict):
        results_str = coerce_to_str(results_raw.get("finding", "")).strip()
        role_eligibility = {
            "role": coerce_to_str(results_raw.get("role", "")).strip().upper() or None,
            "confidence": coerce_to_str(results_raw.get("confidence", "")).strip().upper() or None,
            "source_span": coerce_to_str(results_raw.get("source_span", "")).strip() or None,
        }
    else:
        results_str = coerce_to_str(results_raw).strip()
        role_eligibility = None

    record = {
        "paper_id": paper_id,
        "key_entities": coerce_to_str(data.get("key_entities", "")).strip(),
        "methods": coerce_to_str(data.get("methods", "")).strip(),
        "results": results_str,
        "limitations": limitations,
        "context": coerce_to_str(data.get("context", "")).strip(),
        # Provenance (migration 008): which model/schema version produced this row
        "extractor_model": "deepseek-chat",
        "prompt_version": PASS1_PROMPT_VERSION,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        # Migration 010: which path produced this row, for fidelity measurement
        # (MEASUREMENT_PLAN_extraction_changes_2026-07-03.md Task 0/2)
        "reflection_used": reflection_used,
    }

    # Non-blocking grounding flags. Span: which claimed spans are absent from the
    # source abstract. Relational: spans that are present but never dependency-
    # linked to the results predicate (LILLIE-style, migration 009 nested shape).
    # Neither gates ingestion (pass2/pass3 normalization is intentional).
    flags = grounding_check(record, abstract)
    relation_flags = relation_grounding_check(record, abstract)
    record["grounding_flags"] = {
        "span": flags or None,
        "relational": relation_flags or None,
        # v6: sentence-role eligibility metadata (role/confidence/source_span),
        # stored here instead of new columns — no migration needed.
        "role_eligibility": role_eligibility,
    }
    if flags:
        print(f"  ⚑ ungrounded spans: {flags}")
    if relation_flags:
        print(f"  ⚑ relational flags: {relation_flags}")

    try:
        supabase.table("pass_1").insert(record).execute()
        return True
    except Exception as e:
        print(f"  ✗ Insert failed: {title[:60]} — {e}")
        return False

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pass 1 extraction.")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N papers (0 = all) — for measured cost sampling")
    args = ap.parse_args()

    papers = get_unprocessed()
    if args.limit:
        papers = papers[:args.limit]
        print(f"⚠ --limit {args.limit}: measuring on a sample of {len(papers)} papers\n")
    print(f"Found {len(papers)} papers to process\n")

    ok = 0
    failed = 0
    failed_ids = []
    t_batch_start = time.monotonic()

    # Concurrency: process_paper is independent per paper (its own DeepSeek calls + its own
    # pass_1 insert), so papers run concurrently instead of serially. cost_meter is
    # thread-safe (deepseek_cost.CostMeter locks its accumulate); reflection_stats counters
    # are diagnostic only. Worker count is env-overridable; default 6 balances throughput
    # against DeepSeek rate limits (client has timeout=60 + max_retries=2 to ride out 429s).
    from concurrent.futures import ThreadPoolExecutor, as_completed
    WORKERS = int(os.getenv("PASS1_WORKERS", "6"))
    # Budget ceiling (USD) — the cost analog of ingest's max_candidates safety cap. When
    # measured spend crosses it, cancel all not-yet-started papers and stop; already-running
    # workers finish. Resumable: get_unprocessed() skips completed papers on the next run.
    # 0 = no cap. Set via PASS_MAX_USD to protect a limited DeepSeek balance.
    MAX_USD = float(os.getenv("PASS_MAX_USD", "0"))
    total = len(papers)
    print(f"Processing with {WORKERS} concurrent workers"
          + (f" | budget cap ${MAX_USD:.2f}" if MAX_USD else " | no budget cap") + "\n")

    done = 0
    budget_stopped = False
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        future_to_paper = {pool.submit(process_paper, p): p for p in papers}
        for fut in as_completed(future_to_paper):
            if fut.cancelled():
                continue  # cancelled after budget cap — never ran, resumable next time
            paper = future_to_paper[fut]
            done += 1
            try:
                success = fut.result()
            except Exception as e:
                success = False
                print(f"  ✗ worker crashed on {paper['paper_id']}: {e}")
            if success:
                ok += 1
            else:
                failed += 1
                failed_ids.append(paper["paper_id"])
            if done % 50 == 0:
                elapsed = time.monotonic() - t_batch_start
                rate = done / (elapsed / 60) if elapsed else 0
                print(f"  ⏱ {done}/{total} processed ({ok} ok, {failed} failed) | "
                      f"{elapsed/60:.1f} min | {rate:.0f} papers/min | "
                      f"cost so far ${cost_meter.cost:.4f}", flush=True)
            if MAX_USD and not budget_stopped and cost_meter.cost >= MAX_USD:
                budget_stopped = True
                print(f"\n⚠ BUDGET CAP ${MAX_USD:.2f} reached at ${cost_meter.cost:.4f} after "
                      f"{done} papers — cancelling remaining work. Re-run pass1.py to resume "
                      f"once balance allows.\n", flush=True)
                for f in future_to_paper:
                    if not f.done():
                        f.cancel()

    batch_wall_clock_s = time.monotonic() - t_batch_start

    print(f"\nPass 1 complete — {ok} succeeded, {failed} failed")
    # Measured cache-aware cost across ALL calls + per-paper projection to full corpus.
    print(f"💵 {cost_meter.summary('Pass 1 (measured)')}")
    if ok + failed:
        per_paper = cost_meter.cost / (ok + failed)
        print(f"   ${per_paper:.6f}/paper processed → projected for 10,000 papers: "
              f"${per_paper * 10000:.2f}")
    print(f"Reflection retries: {reflection_stats['reflection_attempted']} attempted, "
          f"{reflection_stats['reflection_recovered']} recovered, "
          f"{reflection_stats['reflection_still_failed']} still failed")

    # Task 5 (MEASUREMENT_PLAN_extraction_changes_2026-07-03.md): cost/latency of
    # the reflection path specifically. First measurement — new baseline, no
    # pre-session number to diff against.
    added_cost_usd = (
        reflection_stats["reflection_prompt_tokens"] / 1_000_000 * _DEEPSEEK_INPUT_USD_PER_M
        + reflection_stats["reflection_completion_tokens"] / 1_000_000 * _DEEPSEEK_OUTPUT_USD_PER_M
    )
    recovered = reflection_stats["reflection_recovered"]
    cost_per_recovered = added_cost_usd / recovered if recovered else float("nan")
    print(f"Batch wall-clock: {batch_wall_clock_s:.1f}s total, "
          f"{reflection_stats['reflection_latency_s']:.1f}s ({reflection_stats['reflection_latency_s']/batch_wall_clock_s*100 if batch_wall_clock_s else 0:.1f}%) "
          f"spent in reflection calls")
    print(f"Reflection token cost (est., cache-miss pricing): "
          f"{reflection_stats['reflection_prompt_tokens']} prompt + "
          f"{reflection_stats['reflection_completion_tokens']} completion tokens "
          f"= ${added_cost_usd:.4f}")
    print(f"Cost per additional paper recovered: "
          f"{'$%.4f' % cost_per_recovered if recovered else 'n/a (0 recovered)'}")

    if failed_ids:
        print(f"\nFailed paper IDs ({len(failed_ids)}):")
        for pid in failed_ids:
            print(f"  {pid}")
        print("\nThese papers have no pass_1 entry and will be skipped by pass2.py.")
        print("Review manually or re-run pass1.py to retry.")