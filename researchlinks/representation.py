"""Evidence-preserving first pass, not a mechanism classifier."""
import re

VERSION = "evidence-cues-v1"
CUES = {
    "causal language": re.compile(r"\b(?:caus(?:e|es|ed|ing)|leads? to|led to|driv(?:e|es|en|ing)|trigger(?:s|ed|ing)?|result(?:s|ed|ing)? in|mediat(?:e|es|ed|ing)|induc(?:e|es|ed|ing))\b", re.I),
    "change language": re.compile(r"\b(?:increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|amplif(?:y|ies|ied)|suppress(?:es|ed|ion)?)\b", re.I),
    "condition language": re.compile(r"\b(?:under|when|if|threshold|constraint|limit(?:s|ed)?)\b", re.I),
}
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

def evidence_pass(abstract):
    """Return exact abstract spans; cues are lexical signals, not verified relations."""
    text = abstract if isinstance(abstract, str) else ""
    boundaries = list(BOUNDARY.finditer(text))
    starts = [0] + [m.end() for m in boundaries]
    ends = [m.start() for m in boundaries] + [len(text)]
    evidence = []
    for start, end in zip(starts, ends):
        fragment = text[start:end]
        left = len(fragment) - len(fragment.lstrip())
        right = len(fragment.rstrip())
        start, end = start + left, start + right
        span = text[start:end]
        cues = [name for name, pattern in CUES.items() if pattern.search(span)]
        if span and cues:
            evidence.append({"start": start, "end": end, "text": span, "cues": cues})
    return {"version": VERSION, "family": None, "family_status": "unassigned", "evidence": evidence}
