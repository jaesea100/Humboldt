"""Train-only, license-selected CPR closed-pool diagnostic; not human gold."""
import hashlib, json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from representation import evidence_pass
root = Path("data/CPR")
rows = [json.loads(line) for line in (root / "train.jsonl").open()]
docs = {}
for line in (root / "papers.jsonl").open():
    p = json.loads(line)
    if isinstance(p.get("abstract"), str) and p["abstract"].strip():
        docs[p["corpusid"]] = p["abstract"].strip()
eligible = []
for r in rows:
    q, pos = r["q_corpusid"], r["positive"]["corpusid"]
    neg = [n["corpusid"] for n in r["negatives"] if n["corpusid"] in docs]
    if q in docs and pos in docs and len(neg) >= 3 and len(set([q, pos] + neg)) == len(neg) + 2:
        eligible.append((r["query_id"], q, pos, neg))
eligible.sort(key=lambda x: hashlib.sha256(x[0].encode()).hexdigest())
dev, reserved = eligible[:len(eligible)//2], eligible[len(eligible)//2:]
ids = sorted({i for _, q, pos, neg in dev for i in [q, pos] + neg})
ix = {pid: i for i, pid in enumerate(ids)}
cues = {pid: " ".join(e["text"] for e in evidence_pass(docs[pid])["evidence"]) for pid in ids}
views = {"full": [docs[i] for i in ids], "cue": [cues[i] or docs[i] for i in ids]}
results = {}
for name, texts in views.items():
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    per = []
    for query_id, q, pos, neg in dev:
        scores = (matrix[ix[q]] @ matrix[[ix[i] for i in [pos] + neg]].T).toarray().ravel()
        p, ns = float(scores[0]), [float(x) for x in scores[1:]]
        greater = sum(n > p + 1e-12 for n in ns)
        equal = 1 + sum(abs(n - p) <= 1e-12 for n in ns)
        pair = sum(1 if p > n + 1e-12 else 0.5 if abs(p - n) <= 1e-12 else 0 for n in ns) / len(ns)
        rr = sum(1 / (greater + k) for k in range(1, equal + 1)) / equal
        per.append({"query_id": query_id, "negatives": len(neg), "pairwise": pair, "rr": rr, "top1": 1/equal if greater == 0 else 0})
    results[name] = {"mean_pairwise": sum(r["pairwise"] for r in per)/len(per), "mean_rr": sum(r["rr"] for r in per)/len(per), "mean_top1": sum(r["top1"] for r in per)/len(per), "per_query": per}
out = {"scope": "CPR train, SHA256-ordered half of eligible source+positive abstracts with >=3 available negatives; TF-IDF within reduced supplied pools", "limitations": "Citation-grounded but LLM-filtered judgments, not independent human labels. License-selected, tiny, field-skewed, generated selection; missing candidates omitted. Transductive IDF. Not site BGE, held-out official eval, corpus recall or proof of mechanisms.", "eligible": len(eligible), "dev": len(dev), "reserved": len(reserved), "dev_ids": [r[0] for r in dev], "reserved_ids": [r[0] for r in reserved], "documents": len(ids), "cue_fallbacks": sum(not cues[i] for i in ids), "results": results}
(root / "tfidf_subset_dev_results.json").write_text(json.dumps(out, indent=2) + "\n")
print({k: out[k] for k in ("eligible", "dev", "reserved", "documents", "cue_fallbacks")})
print({k: {m: v[m] for m in ("mean_pairwise", "mean_rr", "mean_top1")} for k, v in results.items()})
