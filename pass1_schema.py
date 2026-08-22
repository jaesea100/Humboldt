"""
pass1_schema.py — single source of truth for the pass-1 extraction schema.

Both pass1.py's PROMPT wording and is_valid_extraction() derive their rules
from PASS1_SCHEMA. Before 2026-07-02 those two were maintained independently
(prose in PROMPT, hardcoded literals in the validator) and could drift.

Spec: docs/decisions/EXTRACTION_SCHEMA_GROUNDING_LILLIE_PARSE_2026-07-02.md §Task 1
(PARSE/ARCHITECT-style schema-as-contract, applied as a one-time manual upgrade).
"""

PASS1_SCHEMA = {
    "results": {
        "description": (
            "The single most important finding the paper reports. Must be a finding — "
            "something measured or observed to be true. Not a goal, a method, or a "
            "description of what was studied. Must include what changed or was measured, "
            "under what condition, and to what degree or outcome."
        ),
        "min_length": 40,
        "reject_values": ["none stated"],
        "bad_examples": [
            "The study aims to investigate fatigue behavior of steel.",  # goal, not finding
            "Stiffness increased.",                                       # fragment, no condition/degree
        ],
        "good_example": (
            "The fatigue limit of 316L stainless steel was determined to be 146.45 MPa "
            "under constant-amplitude cyclic loading."
        ),
        # Sentence-role eligibility gate (v6): results is now an object —
        # {finding, source_span, role, confidence}. The string rules above apply
        # to the "finding" sub-field; the sub-fields below gate eligibility.
        # Spec: DRAFT_pass1_role_eligibility_prompt_2026-07-03.md (v2, loosened),
        # backtest: MEASUREMENT_RESULTS_role_eligibility_backtest_2026-07-03.md.
        "subfields": {
            "source_span": {
                "description": (
                    "The sentence(s) in the abstract, copied verbatim or near-verbatim, "
                    "that the finding was drawn from. Must appear in the abstract."
                ),
            },
            "role": {
                "description": (
                    "The rhetorical role of the source_span sentence within the abstract."
                ),
                "allowed_values": ["FINDING", "QUESTION_OR_AIM", "PROCEDURAL_NO_OUTCOME",
                                   "METHOD_DESCRIPTION", "BACKGROUND"],
                "eligible_for_results": ["FINDING"],
            },
            "confidence": {
                "description": (
                    "HIGH if the source_span unambiguously states the finding with its "
                    "outcome/direction/degree; LOW otherwise. LOW is a legitimate answer, "
                    "not a failure."
                ),
                "allowed_values": ["HIGH", "LOW"],
            },
        },
    },
    "methods": {
        "description": (
            "The primary technique used to produce the results. Name the specific "
            "technique, not just its category."
        ),
        "min_length": 20,
        "reject_values": ["none stated"],
        "bad_examples": ["Experimental testing was used."],
        "good_example": (
            "Three-dimensional finite element simulation was used to model crack "
            "propagation under cyclic loading conditions."
        ),
        "categories_hint": ["experimental testing", "computational simulation",
                             "analytical derivation", "observational study"],
    },
    "key_entities": {
        "description": (
            "The primary physical object, material, structure, population, or system "
            "the paper studies. One noun phrase. Not the measurement instrument, not the "
            "researcher, not the application domain."
        ),
        "min_length": 0,
        "reject_values": [],
    },
    "context": {
        "description": (
            "The specific physical phenomenon, engineering problem, or system dynamic "
            "addressed. Not the field name, not the application area."
        ),
        "min_length": 0,
        "reject_values": [],
    },
    "limitations": {
        "description": (
            "Constraints on validity the authors explicitly state. Paraphrase only what "
            "is written — do not infer unstated limitations."
        ),
        "min_length": 0,
        "reject_values": [],
        "allow_none_stated": True,
    },
}

PASS1_PROMPT_VERSION = "v7"  # v7 (2026-07-07): +framework-claim FINDING few-shot (declarative
# correspondence/derivation claims count as findings) — PLAN_pass1_framework_claim_diagnostic_and_fix,
# validated §7 (3/3 fabrications caught, no regression) + §8 (negative controls hold).
# v6 (2026-07-04): sentence-role eligibility gate on results
