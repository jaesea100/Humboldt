"""
verify_hook.py — adversarial grounding gate for outreach-hook bridge claims.

This is the step that would have caught the Expert A failure (active-locomotion
query bridged, wrongly, to a passive capillary-conduction paper). It runs AFTER
explain_connection + guarded_merge, as an independent, adversarial LLM pass that
reads only what a skeptical target researcher would read.

Gate (enforced by callers, see verdict_gate below):
  - verdict == "GROUNDED"          -> a HOOK may be populated in the dossier
  - "SURFACE_ONLY" / "UNSUPPORTED_CLAIM" -> candidate downgraded to HOLD,
    regardless of retrieval score, cliff, or ensemble stability from
    vet_professor.py. This is a NEW, INDEPENDENT gate; it does not replace the
    existing retrieval-quality gates.

Wire-in point: PROFESSOR_VETTING_PROTOCOL.md §6, new step 4.5 — after step 4
("the benefit test"), before Stage 3's Pass-3 red-team.
"""

import os
import json

from openai import OpenAI

VERIFY_PROMPT_VERSION = "v1"  # bump on ANY edit to VERIFY_PROMPT (logged to connection_log)

_deepseek = None


def _client():
    """Lazily construct the DeepSeek client so importing this module (e.g. for
    tests or the deterministic gate) does not require the API key to be set."""
    global _deepseek
    if _deepseek is None:
        _deepseek = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )
    return _deepseek

VERIFY_PROMPT = """You are the target researcher, an expert in your own field, reading this cold. You did NOT
write it and have no stake in it being right.

Your field: {field}
Your query (what you're actually working on): {query}
Claimed bridge from a different field's paper:
  mechanism_paper: {mechanism_paper}
  shared_class: {shared_class}
  framework: {framework}
  hypothesis: {hypothesis}
Source paper abstract (the ONLY grounding for the claim): {abstract}

Answer these in order:
1. relevant_differences: list at least one causally relevant difference between your query's
   mechanism and the source paper's mechanism (empty list only if you genuinely find none).
2. structural_or_surface: does shared_class name a genuine shared CAUSAL structure, or does it
   merely share surface vocabulary (e.g. both papers say "flow," "gradient," "network" without
   the same causal driver)? Answer "STRUCTURAL" or "SURFACE".
3. framework_supported: is framework's formula/method actually stated in the abstract, or
   invented/extrapolated beyond it? Answer "SUPPORTED" or "INVENTED".
4. verdict: given 1-3, would a specialist in {field} accept this bridge, or see it as a
   category error? Answer "GROUNDED" only if structural_or_surface is STRUCTURAL AND
   framework_supported is SUPPORTED. Otherwise "SURFACE_ONLY" or "UNSUPPORTED_CLAIM".

Output JSON only:
{"relevant_differences": ["..."], "structural_or_surface": "STRUCTURAL"|"SURFACE",
 "framework_supported": "SUPPORTED"|"INVENTED", "verdict": "GROUNDED"|"SURFACE_ONLY"|"UNSUPPORTED_CLAIM",
 "reason": "<one sentence, specific>"}"""


def _parse_verify(raw: str) -> dict:
    """Tolerant JSON extraction; conservative default on failure (never GROUNDED)."""
    fallback = {
        "relevant_differences": [],
        "structural_or_surface": None,
        "framework_supported": None,
        "verdict": "UNSUPPORTED_CLAIM",
        "reason": "verifier output could not be parsed; defaulting to non-grounded",
    }
    if not raw:
        return fallback
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return fallback
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return fallback
    if not isinstance(obj, dict) or "verdict" not in obj:
        return fallback
    return obj


def verify_hook(connection: dict, query: str, field: str, abstract: str) -> dict:
    """One LLM call. Adversarial, independent — reads only what a skeptical
    recipient would read. Returns the parsed VERIFY_PROMPT JSON, plus a
    _prompt_version key for provenance logging.

    On any exception, returns a conservative non-grounded verdict (fail closed):
    an unverifiable bridge must NOT populate a hook."""
    try:
        prompt = (VERIFY_PROMPT
                  .replace("{field}", field or "your field")
                  .replace("{query}", query or "")
                  .replace("{mechanism_paper}", connection.get("mechanism_paper", ""))
                  .replace("{shared_class}", connection.get("shared_class", ""))
                  .replace("{framework}", connection.get("framework", ""))
                  .replace("{hypothesis}", connection.get("hypothesis", ""))
                  .replace("{abstract}", (abstract or "Not available")[:1800]))
        response = _client().chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=400,
        )
        result = _parse_verify(response.choices[0].message.content.strip())
    except Exception as e:
        print(f"  verify_hook failed (fail-closed to UNSUPPORTED_CLAIM): {e}")
        result = _parse_verify("")
    result["_prompt_version"] = VERIFY_PROMPT_VERSION
    return result


def verdict_gate(verify_result: dict) -> str:
    """Map a verify_hook verdict to the dossier disposition.
    'HOOK' only when GROUNDED; otherwise 'HOLD'."""
    return "HOOK" if verify_result.get("verdict") == "GROUNDED" else "HOLD"
