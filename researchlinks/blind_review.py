"""Generate a blinded offline comparison, or score a completed JSON export."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEY = ROOT / "data/review_key.json"
PAGE = ROOT / "Humboldt-Review.html"


def generate():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from app_v2 import CORPUS_PATH, INDEX_PATH, RAW
    from fresh_index import load_index
    from rank_abstracts import rank

    rng = random.Random(20261221)
    ids, vectors, meta = load_index(INDEX_PATH, CORPUS_PATH)
    fields = json.loads((RAW / "humboldt_crossfield_labels.json").read_text())["fields"]
    with CORPUS_PATH.open() as f:
        docs = {r["id"]: r for r in map(json.loads, f)}
    texts = {i: docs[i]["abstract"].strip() for i in ids}
    positions = {i: n for n, i in enumerate(ids)}
    matrix = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(
        [texts[i] for i in ids])
    # Sample before looking at retrieval results, equally weighting source fields.
    sources = []
    for field in sorted({fields[i] for i in ids}):
        sources.extend(rng.sample([i for i in ids if fields[i] == field], 3))
    rng.shuffle(sources)
    pairs = []
    methods = {}
    for source in sources:
        j = positions[source]
        excluded = [i for i in ids if texts[i] == texts[source]]
        dense = rank(ids, vectors, vectors[j], fields, "cross", fields[source],
                     excluded, limit=1, group_by_id=texts)[0][0]
        scores = (matrix @ matrix[j].T).toarray().ravel()
        lexical = min((i for i in ids if fields[i] != fields[source] and i not in excluded),
                      key=lambda i: (-scores[positions[i]], i))
        if scores[positions[lexical]] <= 0:
            raise ValueError("No lexical overlap")
        methods[source] = [dense, lexical]
        pairs.append((source, dense))
        if texts[dense] != texts[lexical]:
            pairs.append((source, lexical))
    rng.shuffle(pairs)
    def paper(i):
        return dict(title=docs[i].get("title") or "Untitled", abstract=texts[i])
    cards = [[paper(a), paper(b)] for a, b in pairs]
    lookup = {(a, texts[b]): k for k, (a, b) in enumerate(pairs)}
    rows = [dict(source=a, field=fields[a], candidates=bs,
                 indices=[lookup[a, texts[b]] for b in bs]) for a, bs in methods.items()]
    key = dict(corpus=meta["source_sha256"], rows=rows, count=len(cards))
    key["study"] = hashlib.sha256(json.dumps([key, cards], sort_keys=True).encode()).hexdigest()[:20]
    if KEY.exists() and json.loads(KEY.read_text()) != key:
        raise ValueError("Different study already present. Preserve the original key and page.")
    payload = json.dumps(dict(study=key["study"], cards=cards)).replace("<", r"\u003c")
    html = (ROOT / "review_template.html").read_text().replace("/*DATA*/", payload)
    KEY.write_text(json.dumps(key, indent=2))
    PAGE.write_text(html)
    print(len(rows), "sources,", len(cards), "cards,", 2*len(rows)-len(cards), "shared picks")


def score(key, export):
    answers = export["answers"]
    if export["study"] != key["study"] or not isinstance(answers, list) or len(answers) != key["count"]:
        raise ValueError("Wrong study or card count")
    result = {}
    for column, name in enumerate(("mechanism", "usefulness")):
        if any(not isinstance(a, list) or len(a) != 2 or a[column] not in ("yes", "no", "unclear")
               for a in answers):
            raise ValueError("Finish both ratings on every card before scoring")
        outcomes = [[answers[i][column] for i in row["indices"]] for row in key["rows"]]
        counts = {method: {v: seq.count(v) for v in ("yes", "no", "unclear")}
                  for method, seq in zip(("BGE", "TF-IDF"), zip(*outcomes))}
        counts["BGE_only_yes"] = outcomes.count(["yes", "no"])
        counts["TF-IDF_only_yes"] = outcomes.count(["no", "yes"])
        counts["either_unclear"] = sum("unclear" in pair for pair in outcomes)
        result[name] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", nargs="?", type=Path)
    args = parser.parse_args()
    if args.ratings:
        print(json.dumps(score(json.loads(KEY.read_text()), json.loads(args.ratings.read_text())), indent=2))
    else:
        generate()
