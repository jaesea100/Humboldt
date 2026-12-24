"""Offline functional smoke test; not a retrieval-quality evaluation."""
import argparse
import json
import numpy as np
from fastapi.testclient import TestClient
from app_v2 import CORPUS_PATH, INDEX_PATH, RAW, create_app
from build_index import MODEL
from embed_query import QueryEncoder
from fresh_index import load_index
from token_limits import TokenCounter
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
args = parser.parse_args()
ids, vectors, meta = load_index(INDEX_PATH, CORPUS_PATH)
corpus = {r["id"]: r for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines() for r in [json.loads(line)]}
fields = json.loads((RAW / "humboldt_crossfield_labels.json").read_text(encoding="utf-8"))["fields"]
counter = TokenCounter(MODEL, meta)
candidates = [(i, pid) for i, pid in enumerate(ids) if fields.get(pid) and 25 <= len(corpus[pid]["abstract"].strip()) < 1500]
i, pid = next((i, p) for i, p in candidates if counter(corpus[p]["abstract"]) <= meta["max_seq_length"])
abstract = corpus[pid]["abstract"].strip()
encoder = QueryEncoder(meta, device=args.device)
query = encoder.encode(abstract)
cosine = float(query @ vectors[i])
assert cosine > 0.999, f"Self cosine mismatch: {cosine}"
app = create_app(ids, vectors, meta, corpus, fields, encoder, "/tmp/researchlinks_real_smoke_feedback.jsonl", token_counter=counter)
client = TestClient(app)
assert "compareDialog" in client.get("/").text
assert client.get("/api/search", params={"q": pid}).json()[0]["id"] == pid
status = client.get("/api/status")
assert status.status_code == 200 and status.json()["papers"] == len(ids)
paper = client.get(f"/api/paper/{pid}")
assert paper.status_code == 200 and paper.json()["id"] == pid
all_result = client.get(f"/api/connections/{pid}", params={"scope": "all"})
cross = client.get(f"/api/connections/{pid}", params={"scope": "cross"})
assert all_result.status_code == cross.status_code == 200
all_items, cross_items = all_result.json()["results"], cross.json()["results"]
assert len(all_items) == len(cross_items) == 20
assert all(x["id"] != pid and x["abstract"].strip() != abstract for x in all_items + cross_items)
assert all(x["field"] and x["field"] != fields[pid] for x in cross_items)
assert all(all_items[j]["similarity"] >= all_items[j+1]["similarity"] for j in range(len(all_items)-1))
pasted = client.post("/api/abstract", json={"abstract": abstract, "scope": "all"})
assert pasted.status_code == 200, pasted.text
pasted_by_id = {x["id"]: x["similarity"] for x in pasted.json()["results"]}
common = {x["id"]: x["similarity"] for x in all_items if x["id"] in pasted_by_id}
for items in (all_items, cross_items, pasted.json()["results"]):
    assert len({x["abstract"].strip() for x in items}) == 20
assert len(common) >= 19 and all(abs(score - pasted_by_id[key]) <= 0.001 for key, score in common.items())
too_long = client.post("/api/abstract", json={"abstract": "word " * 900, "scope": "all"})
assert too_long.status_code == 422
discovery=client.post("/v1/discover",json={"problem":abstract,"ranking":"embedding","top_k":5})
assert discovery.status_code == 200,discovery.text
assert discovery.json()["schema_version"] == "2026-12-22"
assert len(discovery.json()["results"]) == 5
assert discovery.json()["ranking"]["applied"] == "embedding"
print(json.dumps({"device": args.device, "status": "functional smoke passed", "papers": len(ids), "sample_id": pid, "self_cosine": cosine, "all_results": len(all_items), "cross_results": len(cross_items), "pasted_overlap": len(common), "discovery_results":len(discovery.json()["results"]),"long_query_status": too_long.status_code, "note": "Not an evaluation of analogy quality."}, indent=2))
