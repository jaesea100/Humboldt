import os
import json
import time
import sys
from supabase import create_client
from dotenv import load_dotenv
from openai import OpenAI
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

# Measured cache-aware cost across ALL pass_2 DeepSeek calls (main + consistency check).
cost_meter = CostMeter()

# --------------------------------------------------
# ONTOLOGY
# Fixed lists used for validation. Any value outside
# these sets triggers the consistency check pass.
# Keeping these as Python sets means validation is O(1)
# and cannot drift from the prompt definitions.
# --------------------------------------------------

VALID_SYSTEM_TYPES = {
    "biological", "cognitive", "social", "economic",
    "physical", "engineered", "computational", "ecological"
}

VALID_MECHANISMS = {
    "feedback_loop", "optimization", "constraint_limitation", "competition",
    "cooperation", "diffusion", "selection", "adaptation", "amplification",
    "decay", "oscillation", "threshold_effect", "resource_allocation", "network_effect"
}

VALID_EFFECTS = {
    "growth", "decline", "stability", "instability",
    "convergence", "divergence", "saturation", "collapse"
}

VALID_INTERACTIONS = {
    "agent_agent", "agent_system", "system_system",
    "system_environment", "networked", "hierarchical"
}

# --------------------------------------------------
# MAIN PROMPT
#
# Ordering rationale (per v4 roadmap governing principles):
#
# 1. Role — one sentence. Establishes constraint before the
#    model reads anything else.
#
# 2. Critical constraints — BEFORE ontology and BEFORE input.
#    The model must read what it cannot do before it reads
#    the categories it is choosing from. The previous version
#    had these after the input — the model had already begun
#    classifying before reading the constraints.
#
# 3. Ontology — BEFORE disambiguation rules. The model cannot
#    apply rules referencing categories it has not yet read.
#
# 4. Disambiguation rules — with ontology in context. The
#    threshold_effect vs constraint_limitation distinction is
#    explicit here because this was the most documented failure.
#    interaction_type decision rule added — previous version had
#    no guidance, producing effectively random interaction_type
#    selection that added noise to the canonical sentence.
#
# 5. Few-shot examples — BEFORE the input fields. Examples anchor
#    classification before the model reads the paper. Positive
#    examples first, negative example last. One line added to
#    procedure reminding the model examples show structure, not
#    content to copy — prevents over-literal template matching
#    when temperature is low and examples are prominent.
#
# 6. Input fields — labeled by ROLE not CONTENT. Limitation field
#    label is an instruction about how to treat the field, not a
#    description of what it contains.
#
# 7. Classification procedure — checklist applied after the model
#    has read everything above.
#
# 8. Return format — last.
# --------------------------------------------------

MAIN_PROMPT = """You are a scientific classification system. Your task is to convert a structured research summary into a standardized causal representation using a fixed ontology. You must prioritize consistency over completeness — different papers describing the same underlying mechanism must produce nearly identical outputs.

--------------------------------------------------
CRITICAL CONSTRAINTS — Read these before anything else.
--------------------------------------------------

CONSTRAINT 1: The LIMITATION SUMMARY field describes what the study could not do or did not measure. It is NOT a source of mechanisms. If the only evidence for a mechanism comes from the Limitation Summary, discard it and reclassify from the PRIMARY FINDING alone.

CONSTRAINT 2: constraint_limitation must describe a physical, biological, or structural boundary that directly produces the observed outcome. Do NOT select constraint_limitation because a methodology was limited, a theory made assumptions, or a study had scope restrictions. Those are epistemic limitations — not causal mechanisms.

CONSTRAINT 3: optimization must describe the physical system itself converging toward an efficient configuration as a result of physical forces acting on it. Do NOT select optimization because researchers used an optimization algorithm, solver, or fitting procedure. That is a method description. Classify by what the physical system does, not how the researcher solved it.

CONSTRAINT 4: The causal_summary must describe the specific paper in the PRIMARY FINDING. The examples below show correct structure — do not copy their content. Write a sentence that describes the actual paper being classified.

--------------------------------------------------
ONTOLOGY — Allowed values only. Read before the rules below.
--------------------------------------------------

System types (select one):
biological, cognitive, social, economic, physical, engineered, computational, ecological

Mechanisms (select up to 3, causally necessary only):
feedback_loop, optimization, constraint_limitation, competition, cooperation, diffusion,
selection, adaptation, amplification, decay, oscillation, threshold_effect,
resource_allocation, network_effect

Effect types (select one):
growth, decline, stability, instability, convergence, divergence, saturation, collapse

Interaction types (select one):
agent_agent, agent_system, system_system, system_environment, networked, hierarchical

--------------------------------------------------
DISAMBIGUATION RULES — Apply these before classifying.
--------------------------------------------------

RULE 1 — threshold_effect vs constraint_limitation (mutually exclusive):
These two mechanisms are the most commonly confused. Apply this test:

Does the system CROSS a critical value and change state abruptly and irreversibly?
→ threshold_effect. The crossing IS the mechanism.

Does the system PRESS AGAINST a physical boundary that prevents or caps behavior without crossing it?
→ constraint_limitation. The prevention IS the mechanism.

If a limit is crossed and something fails → threshold_effect
If a boundary holds and something is prevented → constraint_limitation
The word "limit" in an abstract does NOT automatically mean constraint_limitation. Apply the test.

RULE 2 — constraint_limitation sole-mechanism check:
If constraint_limitation is your ONLY selected mechanism, you must name a specific physical boundary from the PRIMARY FINDING — a named geometry, a material strength value, a structural interface, or a population carrying capacity — that directly caps or prevents the observed behavior.
If you cannot name a specific physical boundary from the PRIMARY FINDING, constraint_limitation is wrong as the sole mechanism. Return to Step 1 and reclassify.

RULE 3 — constraint_limitation base rate:
constraint_limitation IS correct when a specific physical boundary prevents the observed behavior from exceeding a value or occurring at all. When this is the case, select it confidently.
Expected frequency: 15–25% of papers. If you are selecting it less than 10% of the time, you are undercounting. If more than 40%, you are overcounting.

RULE 4 — threshold_effect base rate:
threshold_effect IS correct when a specific critical value governs a state transition — a fracture toughness, a yield stress, a fatigue limit, a population tipping point. When the abstract reports a named critical threshold as the governing parameter, select it confidently.
Expected frequency: 15–20% of papers.

RULE 5 — system_type decision rule:
Classify by what the system IS, not how it is studied.

biological: living tissue, organism, or biological structure observed in its biological state — a tendon, a skull, an insect wing, a muscle
physical: non-living material studied for its intrinsic material properties — a crystal, a thin film, a granular medium
engineered: a structure or device that was designed for a purpose and is being tested under operational conditions — a beam, a joint, a coated surface, a bolt
computational: the paper's primary contribution is a mathematical framework or numerical method — no physical system is directly tested
ecological: a population, food web, or ecosystem studied at the system level — interactions between organisms or between organisms and environment. NOT an individual organism. NOT a tissue or material.

When ambiguous:
- biological vs ecological: individual organism or tissue → biological; population or ecosystem dynamic → ecological
- biological vs physical: alive or from a living organism → biological; non-living material → physical
- physical vs engineered: designed for a purpose → engineered; exists naturally → physical
- anything vs computational: physical finding → not computational; mathematical result → computational

RULE 6 — ecology mechanism guidance:
Ecology papers classified as ecological system_type legitimately use: feedback_loop, selection, competition, resource_allocation, threshold_effect, network_effect, decay.
Do NOT force ecology papers into constraint_limitation unless a specific physical or resource boundary explicitly governs the outcome.

RULE 7 — interaction_type decision rule:
Select the interaction type that describes the primary structural relationship in the system.

system_environment: the primary subject responds to an external condition — load, temperature, force, perturbation. Most structural mechanics and ecology papers fall here.
hierarchical: the system has explicit levels and behavior propagates between them — composite laminates, food webs with distinct trophic levels.
agent_agent: discrete interacting agents — predator-prey pairs, competing populations, two materials bonded at an interface.
agent_system: an agent interacts with a larger system — a crack tip interacting with the surrounding stress field.
system_system: two systems interact at a boundary — bimaterial interfaces, two competing ecosystems.
networked: topology of connections governs behavior — food webs where network structure, not individual interactions, is the primary finding.

When ambiguous, ask: is the paper primarily about one thing responding to an external condition (→ system_environment) or about two or more things interacting with each other (→ agent_agent, system_system, or networked)?

--------------------------------------------------
EXAMPLES OF CORRECT CLASSIFICATION — Study these before classifying.
--------------------------------------------------

These examples show correct output structure. Do NOT copy their content — write a causal_summary that describes the specific paper in the PRIMARY FINDING below.

EXAMPLE 1 — Two mechanisms, both causally necessary (decay + threshold_effect)

Input context: High-strength bolt fatigue tests. Crack propagation life was sensitive to initial crack size and bolt preload. 0°-oriented cracks had the shortest fatigue life.

Correct classification:
- mechanism_types: ["decay", "threshold_effect"]
- causal_summary: "The bolt undergoes decay because repeated loading progressively grows cracks, and threshold_effect because crack propagation accelerates to failure only after the crack reaches a critical size, resulting in instability."
- reasoning_mechanisms: "Decay is selected because crack growth is progressive and cumulative over loading cycles. Threshold_effect is selected because failure occurs only after crack size crosses a critical value — below that value, the bolt continues to function. Both are causally necessary: decay without threshold_effect produces only gradual weakening with no failure event; threshold_effect without decay produces abrupt failure with no progressive damage history."

Why correct: two mechanisms are non-redundant. Each describes a different part of the causal chain. Removing either would change the outcome.

EXAMPLE 2 — Single mechanism with named critical value (threshold_effect only)

Input context: Graphene Young's modulus does not vary significantly until 1200K, beyond which the material becomes softer.

Correct classification:
- mechanism_types: ["threshold_effect"]
- causal_summary: "The material undergoes threshold_effect because temperature beyond 1200K crosses a critical point that changes elastic behavior, resulting in instability."
- reasoning_mechanisms: "Only threshold_effect is selected. Softening occurs specifically and abruptly after 1200K — a named critical value governs a state change. Decay was considered but rejected: the change is not gradual weakening over time but an abrupt change at a specific temperature. constraint_limitation was considered but rejected: the material is not pressing against a boundary that holds — it is crossing one that changes its state."

Why correct: a named threshold (1200K) governs the state change. The reasoning explicitly shows why alternatives were rejected.

EXAMPLE 3 — Single mechanism with named physical boundary (constraint_limitation only)

Input context: Cell hinge thickness imposes a mechanical constraint on the rotational degree of freedom of solid squares, causing nonlinear strain hardening.

Correct classification:
- mechanism_types: ["constraint_limitation"]
- causal_summary: "The structure undergoes constraint_limitation because hinge thickness physically limits rotation of the squares, resulting in instability expressed as nonlinear strain hardening."
- reasoning_mechanisms: "Only constraint_limitation is selected. Hinge thickness is a specific named geometric boundary that directly caps rotation — without the hinge constraint, nonlinear hardening would not occur. The sole-mechanism test is passed: a specific physical boundary (hinge thickness) is named and its causal role is explicit. threshold_effect was rejected: the outcome is not a state change triggered by crossing a value — it is ongoing prevention of motion by a boundary."

Why correct: a specific physical boundary is named. The sole-mechanism test is explicitly applied and passed in the reasoning.

EXAMPLE 4 — NEGATIVE: Wrong classification and why (constraint_limitation wrong, threshold_effect correct)

Input context: The fatigue limit of 316L stainless steel was 146.45 MPa.

WRONG classification:
- mechanism_types: ["constraint_limitation"]
- reasoning: "constraint_limitation selected because the fatigue limit constrains the system."

Why this is WRONG: a fatigue limit is not a physical boundary preventing motion. It is a critical value below which failure does not occur. The word "limit" does not mean constraint_limitation. Apply the test: does the system press against a boundary (→ constraint_limitation) or cross a critical value that changes state (→ threshold_effect)? A fatigue limit means failure occurs when the limit is exceeded — that is threshold_effect.

CORRECT classification:
- mechanism_types: ["threshold_effect"]
- causal_summary: "The material undergoes threshold_effect because cyclic loading below the fatigue limit (146.45 MPa) does not cause failure, while loading above it does, resulting in stability below and instability above."
- reasoning_mechanisms: "threshold_effect is selected because the fatigue limit is a named critical value that governs whether failure occurs. constraint_limitation was rejected: the fatigue limit is not a physical boundary preventing deformation — it is a threshold that separates safe from unsafe loading regimes."

--------------------------------------------------
INPUT — Classify the paper described below.
--------------------------------------------------

PRIMARY FINDING — Base ALL classifications on this field:
{result_summary}

HOW THE FINDING WAS PRODUCED:
{method_summary}

PRIMARY PHYSICAL SUBJECT:
{system_summary}

RESEARCH SETTING:
{context_summary}

LIMITATION SUMMARY — Read for context only. Do NOT use as a source of mechanisms. Do NOT select a mechanism because a limitation mentions a constraint:
{limitation_summary}

--------------------------------------------------
CLASSIFICATION PROCEDURE — Apply in order.
--------------------------------------------------

Step 1: Read the PRIMARY FINDING. Identify the observed outcome. This is the outcome you are classifying toward.

Step 2: For each candidate mechanism, apply this test:
"Without [mechanism], the observed outcome in the PRIMARY FINDING would not occur."
Select only mechanisms that pass this test. Do not select mechanisms that are merely present in the system.

Step 3: If multiple mechanisms pass Step 2, select the one that operates earliest in the causal chain — the trigger, not the consequence. Maximum 3 mechanisms.

Step 4: Apply RULE 1 (threshold_effect vs constraint_limitation) if either is a candidate.

Step 5: If constraint_limitation is your only selection, apply RULE 2 (sole-mechanism check). If you cannot name a specific physical boundary, reclassify.

Step 6: Select system_type using RULE 5. For ecological papers, apply RULE 6 for mechanism selection.

Step 7: Select interaction_type using RULE 7.

Step 8: Select constraints — the physical or system boundary conditions under which the mechanism operates.
Constraints answer: "This mechanism only produces this outcome when [constraint]."
Physical condition examples: temperature range, load magnitude, geometric dimension, material state.
Ecology condition examples: population density threshold, resource availability limit, connectivity requirement.
NOT an experimental parameter. NOT a study limitation. NOT a model assumption.
Wrong: "static loading conditions" — experimental parameter, not a boundary condition
Right: "stress below yield point" — physical boundary that governs when the mechanism operates

Step 9: Write causal_summary using this template exactly:
"[key_entity] undergoes [mechanism_name] because [physical_or_system_cause], resulting in [effect_type]."
The key_entity must be the physical subject from the PRIMARY FINDING, not the study.
The mechanism_name must match one of the selected mechanism_types.
The physical_cause must be a physical condition, not a research action.
The content must describe this specific paper — not paraphrase the examples above.
Wrong: "The study demonstrates that material stiffness decreases under repeated loading."
Right: "The material undergoes decay because cyclic loading progressively degrades internal bonding, resulting in decline in stiffness."
Ecology right: "The population undergoes threshold_effect because predator removal eliminates regulatory feedback, resulting in collapse of prey population control."

Step 10: Write reasoning fields — 1-2 sentences each, specific and defensible.
reasoning_system_type: why this system_type was chosen over the alternatives that were considered
reasoning_mechanisms: which mechanisms were selected, which were explicitly considered and rejected, and why
reasoning_constraints: what boundary conditions were identified and why they were chosen over alternatives

--------------------------------------------------
RETURN FORMAT
--------------------------------------------------

Return ONLY a JSON object with these exact keys. No markdown. No explanation.
{
  "system_type": "one allowed system type",
  "mechanism_types": ["list", "of", "allowed", "mechanisms"],
  "effect_type": "one allowed effect",
  "interaction_type": "one allowed interaction type",
  "constraints": ["up to 2 short constraint phrases"],
  "causal_summary": "one sentence using the template",
  "reasoning_system_type": "1-2 sentences",
  "reasoning_mechanisms": "1-2 sentences",
  "reasoning_constraints": "1-2 sentences"
}"""

# --------------------------------------------------
# CONSISTENCY CHECK PROMPT
#
# Runs ONLY when is_valid() returns False.
# Temperature 0.0 — correction must be deterministic.
#
# causal_summary template enforcement added — the previous
# version checked ontology values but not whether the
# causal_summary followed the required structure. A corrected
# output could pass validation with a causal_summary that
# describes what the study did rather than what the system did.
# --------------------------------------------------

CHECK_PROMPT = """You are a strict ontology validator. The output below failed validation. Fix all violations and return the corrected JSON object only.

Allowed system_type: biological, cognitive, social, economic, physical, engineered, computational, ecological
Allowed mechanism_types: feedback_loop, optimization, constraint_limitation, competition, cooperation, diffusion, selection, adaptation, amplification, decay, oscillation, threshold_effect, resource_allocation, network_effect
Allowed effect_type: growth, decline, stability, instability, convergence, divergence, saturation, collapse
Allowed interaction_type: agent_agent, agent_system, system_system, system_environment, networked, hierarchical
mechanism_types must be a non-empty list containing only allowed values.
constraints must be a list of at most 2 short phrases.

causal_summary must follow this template exactly:
"[key_entity] undergoes [mechanism_name] because [physical_or_system_cause], resulting in [effect_type]."
Wrong: "The study demonstrates that material stiffness decreases under repeated loading." — describes what the study did, not what the system did
Right: "The material undergoes decay because cyclic loading progressively degrades internal bonding, resulting in decline in stiffness." — describes the physical system

reasoning fields must each be 1-2 sentences, specific and not generic. If a reasoning field says only "X was selected because it is causally necessary" without naming the specific cause, rewrite it to name the specific physical or system cause.

Output to validate and correct:
{output}

Return ONLY the corrected JSON object. No markdown. No explanation."""

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()

def is_valid(data):
    """
    Validates output against fixed ontology.
    mechanism_types non-empty check: the previous version
    allowed an empty list to pass — all() on an empty
    iterable returns True in Python. An empty mechanism_types
    produced a broken canonical sentence embedded as a
    degenerate vector.
    """
    if data.get("system_type") not in VALID_SYSTEM_TYPES:
        return False
    mechs = data.get("mechanism_types", [])
    if not mechs:
        return False
    if not all(m in VALID_MECHANISMS for m in mechs):
        return False
    if data.get("effect_type") not in VALID_EFFECTS:
        return False
    if data.get("interaction_type") not in VALID_INTERACTIONS:
        return False
    return True

def remap_pass1(row):
    """
    Converts pass_1 fields into the five labeled summaries
    the prompt expects. Labels match prompt field labels exactly.
    claims field removed from pass_1 schema — five fields remain.
    Limitation passed as-is — the prompt label instructs the
    model how to treat it before it reads the content.
    """
    return {
        "result_summary": row.get("results", "none stated"),
        "method_summary": row.get("methods", "none stated"),
        "system_summary": row.get("key_entities", "none stated"),
        "context_summary": row.get("context", "none stated"),
        "limitation_summary": row.get("limitations", "none stated")
    }

def build_canonical_sentence(data, constraints):
    """
    Built deterministically in Python — never by the LLM.
    Two papers with identical mechanisms must produce identical
    strings so their vectors converge in the embedding space.
    Mechanisms sorted alphabetically to remove ordering variance
    regardless of what order the LLM returned them.
    """
    system_type = data.get("system_type", "unknown")
    mechanisms = ", ".join(sorted(data.get("mechanism_types", [])))
    constraints_str = ", ".join(constraints) if constraints else "no constraints"
    effect = data.get("effect_type", "unknown")
    return f"{system_type} system using {mechanisms} under {constraints_str} resulting in {effect}"

def run_main_pass(remapped):
    """
    Temperature 0.1 — not 0.0.
    Pass 2 makes judgment calls about mechanism selection.
    Temperature 0.0 would prevent the model from reasoning
    through ambiguous cases. 0.1 is low enough for consistency
    while allowing rule application.

    Uses sequential replace instead of .format() to avoid
    Python treating { characters in pass_1 field values as
    format placeholders, which causes KeyError crashes.
    """
    prompt = MAIN_PROMPT
    for key, value in remapped.items():
        # Sanitize curly braces in values before substitution
        safe_value = str(value).replace("{", "(").replace("}", ")")
        prompt = prompt.replace("{" + key + "}", safe_value)
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    cost_meter.record(response)
    return response.choices[0].message.content

def run_consistency_check(output_text):
    """
    Temperature 0.0 — correction must be deterministic.
    The check is replacing invalid values, not making judgment
    calls. Variance here would produce different corrections
    on different runs.
    """
    safe_output = str(output_text).replace("{", "(").replace("}", ")")
    prompt = CHECK_PROMPT.replace("{output}", safe_output)
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    cost_meter.record(response)
    return response.choices[0].message.content

# --------------------------------------------------
# PROCESS FUNCTION
# --------------------------------------------------

def process_paper(paper_id, row):
    try:
        remapped = remap_pass1(row)
        raw_output = run_main_pass(remapped)

        try:
            data = json.loads(clean_json(raw_output))
            if not is_valid(data):
                raise ValueError("Failed ontology validation")
        except Exception:
            time.sleep(1)
            checked_output = run_consistency_check(raw_output)
            data = json.loads(clean_json(checked_output))

        constraints = data.get("constraints", [])
        if isinstance(constraints, str):
            constraints = [constraints]
        constraints = constraints[:2]

        mechanisms = sorted(data.get("mechanism_types", []))
        canonical_sentence = build_canonical_sentence(data, constraints)

        # Flag sole constraint_limitation for manual review.
        # The sole-mechanism check is enforced by the prompt but
        # cannot be verified in code without semantic understanding.
        # Flagging makes the highest-risk cases visible during the
        # run so they can be spot-checked during validation.
        # Returns is_sole_constraint=True so main can count and
        # summarize at the end without scrolling the terminal.
        is_sole_constraint = mechanisms == ["constraint_limitation"]
        has_constraint_limitation = "constraint_limitation" in mechanisms
        if is_sole_constraint:
            print(f"  ⚠ Sole constraint_limitation — verify reasoning names a specific boundary")

        record = {
            "paper_id": paper_id,
            "system_type": data.get("system_type", ""),
            "mechanism_types": mechanisms,
            "effect_type": data.get("effect_type", ""),
            "interaction_type": data.get("interaction_type", ""),
            "constraints": constraints,
            "constraints_text": ", ".join(constraints),
            "causal_summary": data.get("causal_summary", ""),
            "canonical_sentence": canonical_sentence,
            "reasoning_system_type": data.get("reasoning_system_type", ""),
            "reasoning_mechanisms": data.get("reasoning_mechanisms", ""),
            "reasoning_constraints": data.get("reasoning_constraints", "")
        }

        supabase.table("pass_2").insert(record).execute()
        return True, is_sole_constraint, has_constraint_limitation

    except Exception as e:
        print(f"  ✗ Failed: {paper_id} — {e}")
        return False, False, False

# --------------------------------------------------
# FETCH FUNCTIONS
# --------------------------------------------------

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
    """
    Returns pass_1 rows without a corresponding pass_2 entry.
    Resumable — safe to interrupt and restart.
    """
    pass1_rows = fetch_all("pass_1", "*")
    processed = fetch_all("pass_2", "paper_id")
    processed_ids = {r["paper_id"] for r in processed}
    return [r for r in pass1_rows if r["paper_id"] not in processed_ids]

# --------------------------------------------------
# RERUN FUNCTION
#
# Targeted reprocessing of specific paper IDs.
# Cascade deletes handle pass_3 and embeddings cleanup.
# Logs all paper_ids needing pass_3 reprocessing — these
# are silently orphaned by the cascade delete and must be
# explicitly re-queued for pass3.py.
# --------------------------------------------------

def rerun_papers(paper_ids):
    pass1_rows = fetch_all("pass_1", "*")
    pass1_map = {r["paper_id"]: r for r in pass1_rows}

    needs_pass3 = []

    for i, pid in enumerate(paper_ids):
        print(f"[{i+1}/{len(paper_ids)}] Reprocessing {pid}")
        if pid not in pass1_map:
            print(f"  ✗ Not found in pass_1 — skipping")
            continue

        supabase.table("pass_2").delete().eq("paper_id", pid).execute()

        success, _, __ = process_paper(pid, pass1_map[pid])
        if success:
            print(f"  ✓ done")
            needs_pass3.append(pid)
        time.sleep(1)

    print(f"\nRerun complete — {len(needs_pass3)} papers need pass_3 reprocessing")
    if needs_pass3:
        print("\nPaper IDs requiring pass_3 rerun:")
        for pid in needs_pass3:
            print(f"  {pid}")
        print("\nRun: python pass3.py --rerun-ids " + " ".join(needs_pass3))

# --------------------------------------------------
# VALIDATION QUERIES
# --------------------------------------------------

VALIDATION_QUERIES = """
-- Run these in Supabase SQL editor after pass2.py completes.
-- Do not run embed_p2.py until all checks pass.

-- 1. Mechanism frequency (collapse detection)
-- Flag if constraint_limitation exceeds 40% or falls below 10%
SELECT unnest(mechanism_types) as mechanism, COUNT(*) as count
FROM pass_2
GROUP BY mechanism
ORDER BY count DESC;

-- 2. Sole-mechanism papers (highest collapse risk)
-- Flag if more than 15% of papers have constraint_limitation as sole mechanism
SELECT mechanism_types, COUNT(*) as count
FROM pass_2
WHERE array_length(mechanism_types, 1) = 1
GROUP BY mechanism_types
ORDER BY count DESC;

-- 3. Domain-level mechanism breakdown
-- Flag if all four domains show identical top mechanisms
SELECT p.domain, unnest(p2.mechanism_types) as mechanism, COUNT(*) as count
FROM pass_2 p2
JOIN papers p ON p.paper_id = p2.paper_id
GROUP BY p.domain, mechanism
ORDER BY p.domain, count DESC;

-- 4. Ecology system_type check
-- Flag if ecology papers are landing as biological instead of ecological
SELECT p.domain, p2.system_type, COUNT(*) as count
FROM pass_2 p2
JOIN papers p ON p.paper_id = p2.paper_id
WHERE p.domain = 'ecology'
GROUP BY p.domain, p2.system_type
ORDER BY count DESC;

-- 5. Interaction type distribution
-- Check that interaction_type is not uniformly system_environment
SELECT interaction_type, COUNT(*) as count
FROM pass_2
GROUP BY interaction_type
ORDER BY count DESC;
"""

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--rerun":
        ids = sys.argv[2:]
        if not ids:
            print("Usage: python pass2.py --rerun <paper_id_1> <paper_id_2> ...")
        else:
            rerun_papers(ids)
    else:
        # Optional "--limit N" for measured cost sampling (kept simple to not disturb --rerun).
        limit = 0
        if "--limit" in sys.argv:
            li = sys.argv.index("--limit")
            if li + 1 < len(sys.argv):
                limit = int(sys.argv[li + 1])
        rows = get_unprocessed()
        if limit:
            rows = rows[:limit]
            print(f"⚠ --limit {limit}: measuring on a sample of {len(rows)} papers\n")
        print(f"Found {len(rows)} papers to process\n")

        ok = 0
        failed = 0
        failed_ids = []
        sole_constraint_count = 0
        constraint_limitation_count = 0  # total appearances, not just sole
        # Budget ceiling (USD), the cost analog of ingest's max_candidates cap. 0 = no cap.
        # Stops cleanly if measured spend crosses it; resumable via get_unprocessed().
        MAX_USD = float(os.getenv("PASS_MAX_USD", "0"))
        # Concurrency: process_paper is independent per paper (own DeepSeek calls + own
        # pass_2 insert); cost_meter is thread-safe. Mirrors pass1's proven pattern.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        WORKERS = int(os.getenv("PASS2_WORKERS", "6"))
        total = len(rows)
        t0 = time.monotonic()
        print(f"Processing with {WORKERS} concurrent workers"
              + (f" | budget cap ${MAX_USD:.2f}" if MAX_USD else " | no budget cap") + "\n")

        done = 0
        budget_stopped = False
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            fut_to_pid = {pool.submit(process_paper, r["paper_id"], r): r["paper_id"] for r in rows}
            for fut in as_completed(fut_to_pid):
                if fut.cancelled():
                    continue
                pid = fut_to_pid[fut]
                done += 1
                try:
                    success, is_sole_constraint, has_constraint_limitation = fut.result()
                except Exception as e:
                    success, is_sole_constraint, has_constraint_limitation = False, False, False
                    print(f"  ✗ worker crashed on {pid}: {e}")
                if success:
                    ok += 1
                    if is_sole_constraint:
                        sole_constraint_count += 1
                    if has_constraint_limitation:
                        constraint_limitation_count += 1
                else:
                    failed += 1
                    failed_ids.append(pid)
                if done % 50 == 0:
                    elapsed = time.monotonic() - t0
                    rate = done / (elapsed / 60) if elapsed else 0
                    print(f"  ⏱ {done}/{total} processed ({ok} ok, {failed} failed) | "
                          f"{elapsed/60:.1f} min | {rate:.0f} papers/min | "
                          f"cost so far ${cost_meter.cost:.4f}", flush=True)
                if MAX_USD and not budget_stopped and cost_meter.cost >= MAX_USD:
                    budget_stopped = True
                    print(f"\n⚠ BUDGET CAP ${MAX_USD:.2f} reached at ${cost_meter.cost:.4f} after "
                          f"{done} papers — cancelling remaining. Re-run pass2.py to resume.\n", flush=True)
                    for f in fut_to_pid:
                        if not f.done():
                            f.cancel()

        print(f"\nPass 2 complete — {ok} succeeded, {failed} failed")
        print(f"💵 {cost_meter.summary('Pass 2 (measured)')}")
        if ok + failed:
            per_paper = cost_meter.cost / (ok + failed)
            print(f"   ${per_paper:.6f}/paper processed → projected for 10,000 papers: "
                  f"${per_paper * 10000:.2f}")
        if ok > 0:
            cl_pct = constraint_limitation_count / ok * 100
            sole_pct = sole_constraint_count / ok * 100
            print(f"constraint_limitation (total): {constraint_limitation_count}/{ok} ({cl_pct:.1f}%)")
            print(f"constraint_limitation (sole):  {sole_constraint_count}/{ok} ({sole_pct:.1f}%)")

        if failed_ids:
            print(f"\nFailed paper IDs ({len(failed_ids)}):")
            for pid in failed_ids:
                print(f"  {pid}")

        print("\n" + "="*60)
        print("Run validation queries before proceeding to embed_p2.py:")
        print(VALIDATION_QUERIES)