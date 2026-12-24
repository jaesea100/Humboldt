"""Run on CPR's reconstructed eval/eval_texts.jsonl. Offline, resumable per query."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import numpy as np
from cpr_balanced import STRATA, ROOT


def validate(row):
    if not all(isinstance(row[k], str) and row[k].strip() for k in ("query_id","field","query")):
        raise ValueError("Missing query metadata")
    if Counter(n["stratum"] for n in row["negs"]) != Counter({s:50 for s in STRATA}):
        raise ValueError("Expected 50 negatives per stratum")
    candidates = [row["pos"], *row["negs"]]
    if len({str(c["cid"]) for c in candidates}) != 151:
        raise ValueError("Duplicate candidate")
    for c in candidates:
        if c["cid"] is None or not str(c["cid"]).strip() or not isinstance(c["text"],str) or not c["text"].strip():
            raise ValueError("Missing candidate ID or text")
    return [row["query"]] + [c["text"] for c in candidates]


def evaluate(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (151,) or not np.isfinite(scores).all():
        raise ValueError("Need 151 finite scores")
    diff = scores[1:] - scores[0]
    first = 1 + int(sum(diff > 1e-7))
    count = 1 + int(sum(abs(diff)<=1e-7))
    ranks = range(first, first+count)
    return {**{f"recall@{k}":mean(int(i<=k) for i in ranks) for k in (1,5,10)},
            "mrr@10":mean(1/i if i<=10 else 0 for i in ranks)}


def check_file(path):
    fields, ids = Counter(), set()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            r = json.loads(line)
            validate(r)
            fields[r["field"]] += 1
            ids.add(r["query_id"])
    if len(ids)!=1300 or len(fields)!=26 or set(fields.values())!={50}:
        raise ValueError("Require 1,300 distinct queries, 50 per field")
    return h.hexdigest()


def run(path, device):
    from embed_query import QueryEncoder
    source = check_file(path)
    with np.load(ROOT/"data/humboldt_abstract_index.npz", allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
    encoder = QueryEncoder(meta, device=device)
    encoder._load()
    model = encoder.model
    run_id = f"eval-{source}-{meta['revision']}-{device}"
    cache = ROOT/"data/CPR"/run_id
    cache.mkdir(exist_ok=True)
    rows = []
    with path.open() as f:
        for j,line in enumerate(f):
            row = json.loads(line)
            save = cache/f"{j}.json"
            if not save.exists():
                texts = validate(row)
                lengths = [len(model.tokenizer.encode(t, truncation=False, verbose=False)) for t in texts]
                vectors = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
                if vectors.shape != (152,1024) or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
                    raise ValueError("Invalid vectors")
                scores = vectors[1:] @ vectors[0]
                tmp = save.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(query_id=row["query_id"],scores=scores.tolist(),
                                               truncated=sum(x>model.max_seq_length for x in lengths))))
                tmp.replace(save)
            item = json.loads(save.read_text())
            if item["query_id"] != row["query_id"]:
                raise ValueError("Wrong checkpoint")
            rows.append(dict(query_id=item["query_id"],field=row["field"],truncated=item["truncated"],
                             **evaluate(item["scores"])))
            if (j+1)%25==0:
                print(j+1,"/ 1300",flush=True)
    if check_file(path)!=source:
        raise ValueError("Input changed")
    summary = {k:mean(r[k] for r in rows) for k in ("recall@1","recall@5","recall@10","mrr@10")}
    (cache/"results.json").write_text(json.dumps(dict(run=run_id,summary=summary,rows=rows),indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", choices=("cpu","mps"), default="mps")
    args = parser.parse_args()
    run(args.path,args.device)
