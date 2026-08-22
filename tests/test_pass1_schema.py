"""
test_pass1_schema.py — asserts pass1.py's hand-written PROMPT and
is_valid_extraction() stay in agreement with PASS1_SCHEMA (pass1_schema.py),
the single source of truth for the pass-1 extraction rules.

Spec: docs/decisions/EXTRACTION_SCHEMA_GROUNDING_LILLIE_PARSE_2026-07-02.md
§Task 1, option (b). Run: venv/bin/python test_pass1_schema.py (or pytest).
"""

from pass1_schema import PASS1_SCHEMA
from pass1 import PROMPT, is_valid_extraction


def test_prompt_mentions_every_schema_field():
    for field in PASS1_SCHEMA:
        assert f"{field}:" in PROMPT, f"PROMPT missing field section '{field}:'"
        assert f'"{field}"' in PROMPT, f"PROMPT JSON key list missing '{field}'"


def test_prompt_contains_schema_examples():
    for field, entry in PASS1_SCHEMA.items():
        if "good_example" in entry:
            assert entry["good_example"] in PROMPT, \
                f"PROMPT lost {field}'s good_example"
        for bad in entry.get("bad_examples", []):
            assert bad in PROMPT, f"PROMPT lost {field} bad_example: {bad!r}"


def test_prompt_contains_reject_values():
    for field, entry in PASS1_SCHEMA.items():
        for rv in entry["reject_values"]:
            assert rv in PROMPT, f"PROMPT never states reject value {rv!r} ({field})"


def test_validator_reads_schema_thresholds():
    r_min = PASS1_SCHEMA["results"]["min_length"]
    m_min = PASS1_SCHEMA["methods"]["min_length"]
    ok_results = "x" * r_min
    ok_methods = "y" * m_min
    assert is_valid_extraction({"results": ok_results, "methods": ok_methods})[0]
    assert not is_valid_extraction({"results": "x" * (r_min - 1),
                                    "methods": ok_methods})[0]
    assert not is_valid_extraction({"results": ok_results,
                                    "methods": "y" * (m_min - 1)})[0]
    for rv in PASS1_SCHEMA["results"]["reject_values"]:
        assert not is_valid_extraction({"results": rv, "methods": ok_methods})[0]
    for rv in PASS1_SCHEMA["methods"]["reject_values"]:
        assert not is_valid_extraction({"results": ok_results, "methods": rv})[0]


def test_schema_declares_role_eligibility_subfields():
    """v6: results carries {finding, source_span, role, confidence} sub-fields."""
    sub = PASS1_SCHEMA["results"]["subfields"]
    for key in ("source_span", "role", "confidence"):
        assert key in sub, f"PASS1_SCHEMA['results']['subfields'] missing '{key}'"
    assert sub["role"]["eligible_for_results"] == ["FINDING"]
    assert set(sub["confidence"]["allowed_values"]) == {"HIGH", "LOW"}


def test_prompt_mentions_role_taxonomy_and_subfields():
    sub = PASS1_SCHEMA["results"]["subfields"]
    for role in sub["role"]["allowed_values"]:
        assert role in PROMPT, f"PROMPT never names role '{role}'"
    for key in ("finding", "source_span", "role", "confidence"):
        assert f'"{key}"' in PROMPT, f"PROMPT JSON shape missing results sub-key '{key}'"


def test_validator_role_eligibility_gate():
    """The two v6 rejection conditions (draft §4): role != FINDING, confidence == LOW."""
    r_min = PASS1_SCHEMA["results"]["min_length"]
    m_min = PASS1_SCHEMA["methods"]["min_length"]
    ok_methods = "y" * m_min
    ok_finding = "x" * r_min

    def results_obj(**over):
        base = {"finding": ok_finding, "source_span": "some abstract sentence",
                "role": "FINDING", "confidence": "HIGH"}
        base.update(over)
        return {"results": base, "methods": ok_methods}

    # eligible object passes
    valid, reason, field = is_valid_extraction(results_obj())
    assert valid, f"eligible results object rejected: {reason}"

    # role != FINDING rejects, routed to the results field
    for role in ("QUESTION_OR_AIM", "PROCEDURAL_NO_OUTCOME",
                 "METHOD_DESCRIPTION", "BACKGROUND"):
        valid, reason, field = is_valid_extraction(results_obj(role=role))
        assert not valid and field == "results", f"role {role} not rejected"

    # confidence == LOW rejects
    valid, reason, field = is_valid_extraction(results_obj(confidence="LOW"))
    assert not valid and field == "results"
    assert "low-confidence" in reason

    # finding == "none stated" keeps today's reject behavior
    valid, reason, field = is_valid_extraction(results_obj(finding="none stated"))
    assert not valid and field == "results"

    # legacy plain-string results still validates (RETRY_PROMPT fallback shape)
    assert is_valid_extraction({"results": ok_finding, "methods": ok_methods})[0]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ✓ {name}")
    print("pass1 schema/prompt agreement: OK")
