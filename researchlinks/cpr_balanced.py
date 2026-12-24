"""CPR train diagnostic with released problem statements and balanced distractors."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/CPR"
STRATA = ("q_side", "pos_side", "other")
PER_FIELD = 4


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sample(rows, docs, blocked):
    pools = defaultdict(list)
    for row in rows:
        q = row["query_id"]
        pos = row["positive"]["corpusid"]
        if q in blocked or pos not in docs or not row["query"].strip():
            continue
        by_group = defaultdict(list)
        for n in row["negatives"]:
            if n["corpusid"] in docs:
                by_group[n["stratum"]].append(n["corpusid"])
        if not all(by_group[g] for g in STRATA):
            continue
        ids = [pos] + [min(by_group[g], key=lambda p: digest(f"{q}/{p}")) for g in STRATA]
        if len(set(ids+[row["q_corpusid"]])) == 5 and len({docs[i] for i in ids}) == 4:
            pools[row["field"]].append((q, row["query"], ids))
    used = set()
    selected = []
    for field in sorted(pools, key=lambda f: (len(pools[f]), f)):
        count = 0
        for q, problem, ids in sorted(pools[field], key=lambda x: digest(x[0])):
            if used.intersection(ids):
                continue
            used.update(ids)
            selected.append(dict(field=field, query_id=q, problem=problem, ids=ids))
            count += 1
            if count == PER_FIELD:
                break
        if count != PER_FIELD:
            raise ValueError("Insufficient eligible rows in " + field)
    return selected


def metrics(scores):
    delta = [float(scores[0])-float(x) for x in scores[1:]]
    better = sum(d < -1e-7 for d in delta)
    ties = 1 + sum(abs(d) <= 1e-7 for d in delta)
    wins = [0.5 if abs(d)<=1e-7 else float(d>0) for d in delta]
    return {"top1": 0 if better else 1/ties,
            "rr": mean(1/(better+i) for i in range(1,ties+1)),
            "pairwise": mean(wins), **dict(zip(STRATA,wins))}


def main():
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from embed_query import QueryEncoder
    hashes = {}
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
        hashes[name] = expected
    prior = json.loads((DATA/"tfidf_subset_dev_results.json").read_text())
    blocked = set(prior["dev_ids"] + prior["reserved_ids"])
    with (DATA/"papers.jsonl").open() as f:
        docs = {p["corpusid"]: (p["title"]+". "+p["abstract"].strip()) for p in map(json.loads,f)
                if p.get("title") and (p.get("abstract") or "").strip()}
    with (DATA/"train.jsonl").open() as f:
        rows = sample(map(json.loads,f), docs, blocked)
    if len(rows)!=26*PER_FIELD or len({r["query_id"] for r in rows})!=len(rows):
        raise ValueError("Invalid field coverage or repeated question")
    texts = [t for row in rows for t in [row["problem"]]+[docs[i] for i in row["ids"]]]
    lexical = TfidfVectorizer(stop_words="english",sublinear_tf=True)
    lexical.fit([t for j,t in enumerate(texts) if j%5])
    sparse = lexical.transform(texts)
    with np.load(ROOT/"data/humboldt_abstract_index.npz",allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
    encoder = QueryEncoder(meta, device="cpu")
    encoder._load()
    model = encoder.model
    lengths = [len(model.tokenizer.encode(t, truncation=False, verbose=False)) for t in texts]
    order = sorted(range(len(texts)),key=lengths.__getitem__)
    vectors = np.empty((len(texts),1024),dtype=np.float32)
    for start in range(0,len(order),8):
        batch = order[start:start+8]
        vectors[batch] = model.encode([texts[j] for j in batch], normalize_embeddings=True,
                                      show_progress_bar=False, batch_size=8)
        if start%80==0:
            print(start, "of",len(order),flush=True)
    if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError("Bad vectors")
    for idx,row in enumerate(rows):
        j = idx*5
        row.pop("problem")
        row["lengths"] = lengths[j:j+5]
        row["bge"] = metrics(vectors[j+1:j+5] @ vectors[j])
        row["tfidf"] = metrics((sparse[j+1:j+5] @ sparse[j].T).toarray().ravel())
    summary = {m:{k:mean(r[m][k] for r in rows) for k in rows[0][m]} for m in ("bge","tfidf")}
    out = dict(scope="CPR train only, problem vs title + abstract, four choices. Not official CPR-eval.",
               candidate_order=["positive",*STRATA], seed_rule="SHA256 IDs", per_field=PER_FIELD,
               input_sha256=hashes, revision=meta["revision"], device="cpu",
               truncated=sum(n>model.max_seq_length for n in lengths),summary=summary,rows=rows)
    (DATA/"balanced_train_results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(summary, "truncated",out["truncated"])


if __name__=="__main__":
    main()
