"""
grounding_check.py — deterministic pass-1 extraction grounding (no LLM).

Called from pass1.py right after the existing is_valid_extraction() structural
check. For every free-text span the extraction claims (key_entities, results
snippets), verify it is actually present in the source abstract, by exact
substring OR fuzzy match (rapidfuzz token_sort_ratio >= 85).

NON-BLOCKING: this is a flag, not a hard reject. pass2/pass3 normalization is
intentional (not an error), so ingestion is NOT gated on this. The result is
stored in pass_1.grounding_flags (JSONB) and surfaced as an ungrounded-span
rate diagnostic in stress_test.py.

Spec: IMPLEMENTATION_PLAN_grounding_provenance_2026-07-02.md §5
"""

import re

try:
    from rapidfuzz.fuzz import token_sort_ratio
    _HAVE_RAPIDFUZZ = True
except Exception:                       # pragma: no cover — fall back to exact-only
    _HAVE_RAPIDFUZZ = False
    def token_sort_ratio(a, b):         # conservative stub: 0 unless identical
        return 100.0 if a.strip().lower() == b.strip().lower() else 0.0

FUZZ_THRESHOLD = 85          # rapidfuzz token_sort_ratio >= this counts as grounded
_MIN_SPAN_CHARS = 4          # ignore trivially short spans (articles, symbols)

# Fields checked and how each is split into candidate spans.
_SPLIT_RE = re.compile(r"[;,]|\band\b|\bwith\b|\bvia\b|\busing\b", flags=re.IGNORECASE)


def _spans(text: str) -> list:
    """Split a claimed field into candidate spans worth grounding-checking."""
    if not text:
        return []
    parts = [p.strip() for p in _SPLIT_RE.split(text)]
    return [p for p in parts if len(p) >= _MIN_SPAN_CHARS and p.lower() != "none stated"]


def _is_grounded(span: str, source_text: str, source_lower: str) -> bool:
    if span.lower() in source_lower:            # exact substring (cheap path)
        return True
    if not _HAVE_RAPIDFUZZ:
        return False
    # Fuzzy: slide the span against comparably sized windows of the source.
    span_len = len(span.split())
    words = source_text.split()
    if span_len == 0:
        return True
    for i in range(0, max(1, len(words) - span_len + 1)):
        window = " ".join(words[i:i + span_len])
        if token_sort_ratio(span.lower(), window.lower()) >= FUZZ_THRESHOLD:
            return True
    return False


def grounding_check(extraction: dict, source_text: str) -> dict:
    """Returns {field: [ungrounded spans]}. Empty dict == fully grounded.
    Deterministic, no LLM call."""
    source_text = source_text or ""
    source_lower = source_text.lower()
    flags = {}
    for field in ("key_entities", "results"):
        ungrounded = [s for s in _spans(str(extraction.get(field, "")))
                      if not _is_grounded(s, source_text, source_lower)]
        if ungrounded:
            flags[field] = ungrounded
    return flags


# --------------------------------------------------
# Relational grounding (LILLIE §6 Triple Refinement, scaled down)
# Spec: docs/decisions/EXTRACTION_SCHEMA_GROUNDING_LILLIE_PARSE_2026-07-02.md §Task 3
# --------------------------------------------------

_MAX_DEP_EDGES = 4       # max undirected dependency-tree distance entity <-> predicate
_nlp = None
_nlp_load_failed = False


def _load_nlp():
    """Lazy spaCy singleton. Returns None (check silently skipped) if spacy or
    en_core_web_sm is missing — same graceful-degradation pattern as rapidfuzz."""
    global _nlp, _nlp_load_failed
    if _nlp is None and not _nlp_load_failed:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception:                    # pragma: no cover
            _nlp_load_failed = True
    return _nlp


def _tree_distance(a, b):
    """Undirected dependency-tree distance between two tokens in one sentence."""
    depth_from_a = {}
    tok, d = a, 0
    while True:
        depth_from_a[tok.i] = d
        if tok.head == tok:
            break
        tok, d = tok.head, d + 1
    tok, d = b, 0
    while True:
        if tok.i in depth_from_a:
            return d + depth_from_a[tok.i]
        if tok.head == tok:
            break
        tok, d = tok.head, d + 1
    return float("inf")


def _content_words(nlp, text):
    return [t.lower_ for t in nlp(text) if t.is_alpha and not t.is_stop]


def relation_grounding_check(extraction: dict, source_text: str) -> dict:
    """LILLIE-scaled-down (not a reimplementation of their rule-based extractor).
    For key_entities and results — the same two fields grounding_check() already
    covers — after span-presence passes, verify the entity span and the results
    span's core predicate are connected within a bounded dependency-parse distance
    in the source text (same sentence, sharing a root verb or a dependency path of
    <= N edges). Catches what span-matching cannot: real, correctly-spelled terms
    with an invented or reversed relationship between them.
    Non-blocking. Returns {field: reason} — only for spans that PASS span-grounding
    but FAIL relational grounding, since ungrounded spans are already flagged
    upstream by grounding_check().
    Conservative by design: if spaCy is unavailable, no predicate can be
    identified, or an entity anchor cannot be located, it declines to flag."""
    nlp = _load_nlp()
    source_text = source_text or ""
    if nlp is None or not source_text.strip():
        return {}
    source_lower = source_text.lower()

    # Core predicate lemmas of the results claim: sentence-root verbs first,
    # falling back to any verb. No verb at all -> heuristic declines to judge.
    results_text = str(extraction.get("results", ""))
    results_doc = nlp(results_text)
    pred_lemmas = {s.root.lemma_.lower() for s in results_doc.sents
                   if s.root.pos_ in ("VERB", "AUX")}
    if not pred_lemmas:
        pred_lemmas = {t.lemma_.lower() for t in results_doc if t.pos_ == "VERB"}
    if not pred_lemmas:
        return {}

    # Entity anchors: content words of each key_entities span that already
    # passed span-grounding (ungrounded spans are flagged upstream, not here).
    entity_spans = [s for s in _spans(str(extraction.get("key_entities", "")))
                    if _is_grounded(s, source_text, source_lower)]
    results_grounded = all(_is_grounded(s, source_text, source_lower)
                           for s in _spans(results_text))

    source_doc = nlp(source_text)
    pred_tokens_by_sent = {}
    for sent in source_doc.sents:
        toks = [t for t in sent if t.pos_ in ("VERB", "AUX")
                and t.lemma_.lower() in pred_lemmas]
        if toks:
            pred_tokens_by_sent[sent.start] = toks

    flags = {}

    # Predicate never appears in the source at all: the results claim's core
    # relation is not stated anywhere, even though its spans are present.
    if results_grounded and results_text.strip() and not pred_tokens_by_sent:
        flags["results"] = (f"results predicate(s) {sorted(pred_lemmas)} not found "
                            f"in source text despite span-grounded results")
        return flags

    for span in entity_spans:
        words = set(_content_words(nlp, span))
        if not words:
            continue
        anchored, connected = False, False
        best_distance = float("inf")
        for sent in source_doc.sents:
            anchors = [t for t in sent if t.lower_ in words]
            if not anchors:
                continue
            anchored = True
            for pred_tok in pred_tokens_by_sent.get(sent.start, []):
                d = min(_tree_distance(a, pred_tok) for a in anchors)
                best_distance = min(best_distance, d)
                if d <= _MAX_DEP_EDGES:
                    connected = True
                    break
            if connected:
                break
        if anchored and not connected:
            # best_distance stays inf when the anchor's sentence has no
            # predicate token at all (measured against a different sentence).
            actual = "no predicate in same sentence" if best_distance == float("inf") \
                else f"actual: {int(best_distance)}"
            flags.setdefault("key_entities", []).append(
                f"'{span}' never within {_MAX_DEP_EDGES} dependency edges of results "
                f"predicate(s) {sorted(pred_lemmas)} in any source sentence ({actual})")
    return flags
