"""
test_explain_endpoint.py — the lazy /explain endpoint (one paper on demand).

Guards two behaviors: below the 0.40 score floor no LLM call happens and an
empty connection is returned; above it, the endpoint returns the connection
with the internal `text`/`_status` keys stripped (same filtering /query does).

explain_connection is monkeypatched so no real LLM/DB is touched. The endpoint
function is called directly (require_user returns None with auth off, so no
FastAPI app/lifespan/model load is needed).

Run: PUZZLE_REQUIRE_AUTH=off ~/puzzle-venv/bin/python -m pytest test_explain_endpoint.py -q
"""
import server
from server import ExplainRequest


def test_below_floor_returns_empty_without_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(
        server, "explain_connection",
        lambda q, p: (calls.append(1), {"shared_class": "x"})[1],
    )
    out = server.explain_one(
        ExplainRequest(query="q", paper={"score": 0.30}), user=None, _rl=None
    )
    assert out == {"connection": {}}
    assert calls == []   # LLM path never entered below the floor


def test_above_floor_returns_filtered_connection(monkeypatch):
    monkeypatch.setattr(
        server, "explain_connection",
        lambda q, p: {"shared_class": "s", "mechanism_query": "m",
                      "text": "t", "_status": "ok"},
    )
    out = server.explain_one(
        ExplainRequest(query="q", paper={"score": 0.80}), user=None, _rl=None
    )
    assert out["connection"] == {"shared_class": "s", "mechanism_query": "m"}
