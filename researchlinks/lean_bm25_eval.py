"""Preregistered full-library comparison on previously unscored Lean proof states."""
import argparse
import json
from time import perf_counter

import numpy as np

from fresh_index import digest_file
from lean_bm25 import LeanBM25Index
from lean_premise_eval import ROOT, SOURCE, HASHES, ordered, read_sources
from lean_premise_holdout import paired
from lean_search import LeanLexicalIndex


OUT=ROOT/"bm25_holdout"
PLAN=OUT/"plan.json"
RESULT=OUT/"results.json"


def plan(queries,labels):
    prior=[ROOT/"plan.json",ROOT/"holdout/plan.json"]
    used=set().union(*(set(json.loads(p.read_text())["query_ids"]) for p in prior))
    used_text={queries[q] for q in used}
    used_positives=set().union(*(labels[q] for q in used))
    selected=[];seen=set()
    for q in ordered(labels,"researchlinks-lean-bm25-holdout-v1"):
        if q in used or queries[q] in used_text or queries[q] in seen or labels[q]&used_positives:continue
        selected.append(q);seen.add(queries[q])
        if len(selected)==128:break
    if len(selected)!=128:raise ValueError("Insufficient disjoint labeled proof states")
    return {"source_hashes":HASHES,"prior_plan_hashes":[digest_file(p) for p in prior],"query_ids":selected,
            "index_manifests":{"char_tfidf":digest_file(ROOT/"lexical_full/manifest.json"),
                               "bm25":digest_file(ROOT/"bm25_full/manifest.json")},
            "protocol":"128 hash-selected proof states with disjoint query IDs, exact query texts and labeled premise IDs from both prior samples. All 180944 declarations eligible. Character TF-IDF; namespace-aware Unicode token BM25 k1=1.2 b=0.75; equal-weight reciprocal rank fusion over the first 1000 positive-scoring candidates from each, constant 60. Primary MRR@100, secondary Hit@1/10/50/100, macro Recall@10/50/100. Paired query bootstrap and random sign flips for BM25 and fusion versus TF-IDF, nominal inference because theorem/file clusters are unavailable. No exclusions or tuning after scoring."}


def rank(scores,ids,limit=1000):
    return sorted(np.flatnonzero(scores>0),key=lambda i:(-float(scores[i]),ids[i]))[:limit]


def metrics(order,positive):
    ranks=[i for i,cid in enumerate(order[:100],1) if cid in positive]
    return {"mrr@100":1/min(ranks) if ranks else 0,
            **{f"hit@{k}":int(any(r<=k for r in ranks)) for k in (1,10,50,100)},
            **{f"recall@{k}":sum(r<=k for r in ranks)/len(positive) for k in (10,50,100)}}


def evaluate(frozen,queries,labels):
    lexical=LeanLexicalIndex(SOURCE/"corpus.jsonl",ROOT/"lexical_full")
    bm25=LeanBM25Index(SOURCE/"corpus.jsonl",ROOT/"bm25_full")
    if lexical.ids!=bm25.ids:raise ValueError("Corpus order mismatch")
    ids=lexical.ids;rows=[]
    for i,q in enumerate(frozen["query_ids"]):
        state=queries[q];start=perf_counter()
        char_scores=(lexical.matrix @ lexical.vectorizer.transform([state]).T).toarray().ravel()
        char_order=rank(char_scores,ids)
        char_ms=(perf_counter()-start)*1000
        start=perf_counter();bm_order=rank(bm25.scores(state),ids);bm_ms=(perf_counter()-start)*1000
        fused=np.zeros(len(ids))
        for order in (char_order,bm_order):fused[order]+=1/(60+np.arange(1,len(order)+1))
        fused_order=rank(fused,ids)
        row={"query_id":q,"latency_ms":{"char_tfidf":char_ms,"bm25":bm_ms}}
        for name,order in (("char_tfidf",char_order),("bm25",bm_order),("fusion",fused_order)):
            row[name]=metrics([ids[j] for j in order],labels[q])
        rows.append(row)
        if (i+1)%16==0:print(f"Scored {i+1}/{len(frozen['query_ids'])}",flush=True)
    summary={name:{metric:float(np.mean([r[name][metric] for r in rows])) for metric in rows[0][name]}
             for name in ("char_tfidf","bm25","fusion")}
    comparisons={name:paired([r[name]["mrr@100"] for r in rows],[r["char_tfidf"]["mrr@100"] for r in rows])
                 for name in ("bm25","fusion")}
    return {"plan_hash":digest_file(PLAN),"candidate_count":len(ids),"query_count":len(rows),
            "summary":summary,"comparisons":comparisons,"rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("command",choices=("freeze","score"));args=parser.parse_args()
    _,queries,labels=read_sources();frozen=plan(queries,labels);OUT.mkdir(exist_ok=True)
    if args.command=="freeze":
        with PLAN.open("x") as f:json.dump(frozen,f,indent=2)
        print(f"Frozen {len(frozen['query_ids'])} new full-library queries")
    else:
        if json.loads(PLAN.read_text())!=frozen or RESULT.exists():raise ValueError("Frozen plan changed or already scored")
        result=evaluate(frozen,queries,labels)
        with RESULT.open("x") as f:json.dump(result,f,indent=2)
        print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
