"""Full-corpus lexical retrieval diagnostic over the frozen disjoint query sample."""
import json
from statistics import mean
from time import perf_counter

from lean_premise_eval import ROOT, SOURCE, read_sources
from lean_search import LeanLexicalIndex


def main():
    plan=json.loads((ROOT/"holdout/plan.json").read_text())
    result_path=ROOT/"holdout/full_lexical_results.json"
    if result_path.exists():raise FileExistsError(result_path)
    _,queries,labels=read_sources()
    index=LeanLexicalIndex(SOURCE/"corpus.jsonl",ROOT/"lexical_full")
    rows=[]
    for qid in plan["query_ids"]:
        start=perf_counter()
        order=[row["_id"] for row,_ in index.query(queries[qid],limit=100)]
        elapsed=(perf_counter()-start)*1000
        ranks=[rank for rank,cid in enumerate(order,1) if cid in labels[qid]]
        rows.append({"query_id":qid,"mrr@100":1/min(ranks) if ranks else 0,
                     "latency_ms":elapsed,
                     **{f"hit@{k}":int(any(rank<=k for rank in ranks)) for k in (1,10,50,100)},
                     **{f"recall@{k}":sum(rank<=k for rank in ranks)/len(labels[qid]) for k in (10,50,100)}})
    summary={key:mean(row[key] for row in rows) for key in rows[0] if key!="query_id"}
    result={"protocol":"Same frozen 128 disjoint proof states; search the complete released declaration corpus using the fixed character 3-5 gram TF-IDF method. MRR truncated at 100. This evaluates positive-only labels without checking import accessibility.",
            "candidate_count":len(index.ids),"query_count":len(rows),"index":index.metadata,"summary":summary,"rows":rows}
    with result_path.open("x") as f:json.dump(result,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
