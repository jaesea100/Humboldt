"""Verify every indexed shortlist and count changes from duplicate removal."""
import json
from collections import defaultdict

from app_v2 import CORPUS_PATH, INDEX_PATH, RAW
from fresh_index import load_index
from rank_abstracts import rank


def main():
    ids, vectors, _ = load_index(INDEX_PATH, CORPUS_PATH)
    with CORPUS_PATH.open(encoding="utf-8") as stream:
        texts = {p["id"]: p["abstract"].strip() for p in map(json.loads, stream)}
    fields = json.loads((RAW / "humboldt_crossfield_labels.json").read_text(encoding="utf-8"))["fields"]
    groups = defaultdict(list)
    for pid in ids:
        groups[texts[pid]].append(pid)

    for scope in ("all", "cross"):
        changed = 0
        for pid, vector in zip(ids, vectors):
            args = (ids, vectors, vector, fields, scope, fields[pid], groups[texts[pid]])
            results = rank(*args, group_by_id=texts)
            distinct = {texts[i] for i, _ in results}
            if len(distinct) != 20 or texts[pid] in distinct:
                raise ValueError(f"Invalid shortlist for {pid} in {scope}")
            if scope == "cross" and any(not fields[i] or fields[i] == fields[pid] for i, _ in results):
                raise ValueError(f"Invalid cross-field result for {pid}")
            # A displaced duplicate always leaves its first copy in the shortlist.
            if any(len(groups[text]) > 1 for text in distinct):
                changed += int(results != rank(*args))
        print(f"{scope}: {len(ids)} verified, {changed} changed", flush=True)


if __name__ == "__main__":
    main()
