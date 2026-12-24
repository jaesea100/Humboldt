"""Train-only quote coverage diagnostic; not relation extraction or retrieval."""
import csv, io, json, re, zipfile
from collections import Counter
from pathlib import Path
from representation import BOUNDARY, CUES
ZIP = Path("data/CHIMERA/recombination_extraction_data.zip")
with zipfile.ZipFile(ZIP) as z:
    rows = list(csv.DictReader(io.TextIOWrapper(z.open("recombination_extraction_data/train.csv"), encoding="utf-8")))
extra = re.compile(r"\b(?:inspir(?:e|ed|es|ing|ation)|combin(?:e|ed|es|ing|ation)|integrat(?:e|ed|es|ing|ion)|blend(?:s|ed|ing)?|coupl(?:e|ed|es|ing))\b", re.I)
def spans(text, mode):
    bounds = list(BOUNDARY.finditer(text))
    starts = [0] + [m.end() for m in bounds]
    ends = [m.start() for m in bounds] + [len(text)]
    out = []
    for a, b in zip(starts, ends):
        piece = text[a:b]
        if any(p.search(piece) for p in CUES.values()) or (mode == "extra" and extra.search(piece)):
            out.append((a, b))
    return out
counts = {mode: Counter() for mode in ("current", "extra")}
invalid = 0
for row in rows:
    text = row["text"]
    entities = json.loads(row["entities"])
    relations = json.loads(row["relations"])
    if isinstance(entities, dict): entities = []
    if isinstance(relations, dict): relations = []
    by_id = {e["tagged_token_id"]: e for e in entities}
    for mode in counts:
        s = spans(text, mode)
        counts[mode]["docs"] += 1
        counts[mode]["docs_with_quotes"] += bool(s)
        counts[mode]["irrelevant_docs"] += row["document_class"] == "irrelevant"
        counts[mode]["irrelevant_with_quotes"] += row["document_class"] == "irrelevant" and bool(s)
        counts[mode]["selected_chars"] += sum(b-a for a,b in s)
        counts[mode]["total_chars"] += len(text)
    for rel in relations:
        linked = [by_id.get(i) for i in rel["entities"]]
        if not linked or any(e is None or text[e["start"]:e["end"]] != e["value"] for e in linked):
            invalid += 1
            continue
        for mode in counts:
            s = spans(text, mode)
            contains = lambda a,b,e: a <= e["start"] and e["end"] <= b
            counts[mode]["links"] += 1
            counts[mode]["all_entities_in_union"] += all(any(contains(a,b,e) for a,b in s) for e in linked)
            counts[mode]["all_entities_in_one_quote"] += any(all(contains(a,b,e) for e in linked) for a,b in s)
print(json.dumps({"scope":"CHIMERA train only; keyword-filtered AI abstracts; explicit blend/inspiration, not causal-mechanism or paper-pair retrieval", "invalid_links":invalid, "counts":counts}, indent=2))
