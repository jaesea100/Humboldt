"""
terminology.py — query-time scientific abbreviation / symbol expansion (§1).

Professor feedback: a domain expert types shorthand ("Q", "IL-1β", "CNS") and
expects the system to understand it. The vector query embeds the raw string, so a
bare abbreviation embeds poorly. This module expands known abbreviations at QUERY
TIME ONLY — it augments the query string before embed() and returns the list of
expansions so the UI can show "Q → blood flow" for the expert to confirm.

Deliberately NOT an ontology and NOT a comprehensive biomedical dictionary
(PLAN_professor_physiology_feedback_response_2026-07-10.md §6): this is a small,
hand-curated, high-precision lexicon scoped to the domains actually in the corpus,
physiology-forward per the demo. Grow it as real professor sessions surface new
shorthand — do not pre-load a giant list (enumeration is a diagnosed failure mode
elsewhere in this project).

Query-time only means: no corpus re-embedding, fully reversible, off-switch
PUZZLE_TERM_EXPAND=off. Expansion is ADDITIVE (the original term is kept), so a
slightly-off expansion can't erase the user's own words.

Precision notes:
  * `ci=False` (case-sensitive) for short/ambiguous tokens ("Q", "MAP", "RL") so
    we only fire on the uppercase form a domain expert actually types.
  * Matching is whole-token (not substring), so "CNS" won't fire inside "CNSomething".
  * We skip an expansion whose words are already present in the query.
"""
import re

# term, expansion, case-insensitive?  Keep this list SMALL and high-precision.
_TERMS = [
    # — neuro / physiology (demo-forward) —
    ("CNS", "central nervous system", True),
    ("PNS", "peripheral nervous system", True),
    ("BBB", "blood-brain barrier", True),
    ("CSF", "cerebrospinal fluid", True),
    ("LTP", "long-term potentiation", True),
    ("LTD", "long-term depression", True),
    ("NMJ", "neuromuscular junction", True),
    ("EPSP", "excitatory postsynaptic potential", True),
    ("IPSP", "inhibitory postsynaptic potential", True),
    ("Q", "blood flow", False),                 # physiology flow/perfusion; uppercase standalone only
    ("MAP", "mean arterial pressure", False),   # ambiguous with "map"; uppercase only
    ("VO2", "oxygen consumption", True),
    ("BP", "blood pressure", False),
    ("HR", "heart rate", False),
    # — immunology / cell —
    ("ROS", "reactive oxygen species", True),
    ("ATP", "adenosine triphosphate", True),
    ("LPS", "lipopolysaccharide", True),
    ("TNF", "tumor necrosis factor", True),
    ("IFN", "interferon", True),
    ("GPCR", "G protein-coupled receptor", True),
    ("IL-1β", "interleukin-1 beta", True),
    ("IL-1b", "interleukin-1 beta", True),
    ("IL-6", "interleukin-6", True),
    ("TNF-α", "tumor necrosis factor alpha", True),
    # — cross-domain / quantitative —
    ("ODE", "ordinary differential equation", True),
    ("PDE", "partial differential equation", True),
    ("SNR", "signal-to-noise ratio", True),
    ("CNN", "convolutional neural network", True),
    ("RL", "reinforcement learning", False),
]


def _compile(term: str, ci: bool):
    # whole-token: not preceded/followed by an alphanumeric. Handles hyphens and
    # non-ASCII (β) via re.escape. Case-sensitive unless ci=True.
    flags = re.IGNORECASE if ci else 0
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", flags)


_COMPILED = [(term, expansion, _compile(term, ci)) for term, expansion, ci in _TERMS]


def expand_query(query: str):
    """Return (expanded_query, expansions).

    expanded_query augments `query` with the expansion words (additive) for embedding.
    expansions is a list of {"term","expansion"} in first-seen order, for the UI.
    Empty list => no change and expanded_query == query.
    """
    if not query:
        return query, []
    q_lower = query.lower()
    seen_exp = set()
    matched = []
    for term, expansion, rx in _COMPILED:
        if rx.search(query):
            key = expansion.lower()
            # skip if the expansion words are already in the query, or a dup expansion
            if key in seen_exp or key in q_lower:
                continue
            seen_exp.add(key)
            matched.append({"term": term, "expansion": expansion})
    if not matched:
        return query, []
    expanded = query + " " + " ".join(m["expansion"] for m in matched)
    return expanded, matched
