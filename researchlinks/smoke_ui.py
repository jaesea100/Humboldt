"""Local UI fixture only; uses three corpus rows and a fake query encoder."""
import json
from app_v2 import CORPUS_PATH, RAW, create_app
from fresh_index import load_index
ids, vectors, meta = load_index("data/smoke_index.npz", CORPUS_PATH, allow_limited=True)
rows = [json.loads(line) for line in CORPUS_PATH.read_text().splitlines()]
corpus = {r["id"]: r for r in rows if r["id"] in ids}
fields = json.loads((RAW / "humboldt_crossfield_labels.json").read_text())["fields"]
class Fake:
    def encode(self, text): return vectors[0]
meta["model"] = "UI FIXTURE ONLY"
app = create_app(ids, vectors, meta, corpus, fields, Fake(), "/tmp/researchlinks_fixture_feedback.jsonl")
