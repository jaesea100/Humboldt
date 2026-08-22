"""
test_terminology.py — precision guards for query-time abbreviation expansion (§1).

The whole value of terminology.expand_query is that it fires on a domain expert's
shorthand but NEVER corrupts an ordinary query. These tests lock that in.

Run: venv/bin/python -m pytest test_terminology.py -q   (or run directly)
"""
from terminology import expand_query


def _terms(q):
    _, m = expand_query(q)
    return {x["term"] for x in m}


def test_expands_known_uppercase_abbrev():
    assert _terms("demyelination of the CNS from biotoxins") == {"CNS"}
    exp, _ = expand_query("demyelination of the CNS from biotoxins")
    assert "central nervous system" in exp  # additive: expansion appended
    assert exp.startswith("demyelination of the CNS")  # original preserved


def test_symbol_and_greek():
    assert _terms("role of IL-1β in neuroinflammation") == {"IL-1β"}


def test_case_sensitive_ambiguous_tokens_do_not_fire_lowercase():
    # "q" as an ordinary word must NOT expand to blood flow; only uppercase "Q".
    assert _terms("the quick brown fox and question q") == set()
    assert _terms("effect of Q on tissue perfusion") == {"Q"}
    # "map" the verb must not trigger MAP -> mean arterial pressure.
    assert _terms("mapping the terrain with a map") == set()


def test_whole_token_only():
    # CNS must not fire inside a larger token.
    assert _terms("CNSomething unrelated toxinCNS") == set()


def test_skips_when_expansion_already_present():
    # If the user already wrote the expansion, don't append a redundant copy.
    assert _terms("reinforcement learning with RL agents") == set()


def test_ordinary_query_is_untouched():
    q = "cascading failure in power grids"
    exp, m = expand_query(q)
    assert exp == q and m == []


def test_multiple_expansions_in_order():
    terms = [x["term"] for x in expand_query("CNS injury and BBB breakdown, ROS signaling")[1]]
    assert terms == ["CNS", "BBB", "ROS"]


def test_empty_query():
    assert expand_query("") == ("", [])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ✓ {fn.__name__}")
    print(f"All {len(fns)} terminology tests passed.")
