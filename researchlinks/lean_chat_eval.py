"""Blinded session-model reranking of formal premises on a fresh full-library sample."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from fresh_index import digest_file
from lean_premise_eval import ROOT, SOURCE, HASHES, read_sources, ordered
from lean_premise_holdout import paired
from lean_search import LeanLexicalIndex


OUT=ROOT/"chat_statement_holdout"
PLAN=OUT/"plan.json"
PACKETS=OUT/"packets.json"
KEY=OUT/"key.json"
RANKINGS=OUT/"rankings.jsonl"
RESULT=OUT/"results.json"
LETTERS="ABCDEFGHIJ"
N=96


def plan(queries, labels):
    previous=[ROOT/"plan.json",ROOT/"holdout/plan.json",ROOT/"bm25_holdout/plan.json",ROOT/"chat_holdout/plan.json"]
    used=set().union(*(set(json.loads(p.read_text())["query_ids"]) for p in previous))
    used_text={queries[q] for q in used}
    used_positives=set().union(*(labels[q] for q in used))
    selected=[];seen=set()
    for q in ordered(labels,"researchlinks-lean-statement-chat-holdout-v2"):
        if q in used or queries[q] in used_text or queries[q] in seen or labels[q]&used_positives:continue
        selected.append(q);seen.add(queries[q])
        if len(selected)==N:break
    if len(selected)!=N:raise ValueError("Insufficient fresh queries")
    return {"source_hashes":HASHES,"earlier_plan_hashes":[digest_file(p) for p in previous],
            "statement_manifest_hash":digest_file(ROOT/"statements.manifest.json"),
            "lexical_manifest_hash":digest_file(ROOT/"statement_lexical/manifest.json"),"query_ids":selected,
            "protocol":"96 hash-selected proof states with distinct query IDs, exact query text and positive premise IDs from all previous experiments, including the retired raw-declaration attempt. Full 180944-declaration character 3-5 gram TF-IDF retrieval over conservatively extracted statement headers. Session ChatGPT blindly reorders first ten candidates, using full proof state and statement-only strings in deterministic shuffled order; no IDs, original rank, scores, positive labels or external lookups. Statement extraction is lexical rather than elaborated Lean syntax; proof origin IDs are unavailable. Instruction: rank declarations by their technical usefulness in advancing the stated goal from the available local hypotheses; prefer applicable premises over lexical resemblance. Return all ten letters once. Primary MRR@10 over all 96 queries (zero if no positive in top ten); secondary Hit@1, with Hit@10 and macro Recall@10 invariant. Paired query bootstrap and random sign flips as in lean_premise_holdout; nominal inference because theorem/file clusters are unavailable. No tuning, exclusions or rescoring after rankings begin. Published positive-only labels and model pretraining overlap are possible."}


def prepare():
    _,queries,labels=read_sources();frozen=plan(queries,labels);OUT.mkdir(exist_ok=True)
    if any(p.exists() for p in (PLAN,PACKETS,KEY,RANKINGS,RESULT)):raise FileExistsError("Frozen artifacts already exist")
    with PLAN.open("x") as f:json.dump(frozen,f,indent=2)
    index=LeanLexicalIndex(ROOT/"statements.jsonl",ROOT/"statement_lexical")
    rng=random.Random(20261223);cards=[];answers=[]
    for q in frozen["query_ids"]:
        found=index.query(queries[q],limit=10)
        if len(found)!=10:raise ValueError("Expected ten positive-scoring candidates for each frozen query")
        ranked=[row["_id"] for row,_ in found]
        shown=list(range(10));rng.shuffle(shown)
        cards.append({"proof_state":queries[q],"options":[found[i][0]["text"] for i in shown]})
        answers.append({"query_id":q,"ranked":ranked,"shown":[ranked[i] for i in shown],"positives":sorted(labels[q])})
    with PACKETS.open("x") as f:json.dump(cards,f,ensure_ascii=False,indent=2)
    with KEY.open("x") as f:json.dump({"plan_hash":digest_file(PLAN),"packets_hash":digest_file(PACKETS),"answers":answers},f,indent=2)
    print(f"Prepared {N} blinded packets")


def choices():
    if not RANKINGS.exists():return []
    rows=[json.loads(line) for line in RANKINGS.read_text().splitlines()]
    if any(row["index"]!=i or sorted(row["order"])!=list(LETTERS) for i,row in enumerate(rows)):
        raise ValueError("Invalid ranking ledger")
    return rows


def batch(start, orders):
    cards=json.loads(PACKETS.read_text());previous=choices()
    if start!=len(previous) or start+len(orders)>N or any(sorted(order)!=list(LETTERS) for order in orders):
        raise ValueError("Invalid batch or ranking permutation")
    if orders:
        with RANKINGS.open("a") as f:
            for i,order in enumerate(orders,start):f.write(json.dumps({"index":i,"order":order})+"\n")
    next_index=start+len(orders)
    if next_index==N:
        print("All rankings committed. Run score.");return
    for i,card in enumerate(cards[next_index:next_index+4],next_index):
        print(i,card["proof_state"],sep="\n")
        for label,option in zip(LETTERS,card["options"]):print(label,option)


def score():
    if RESULT.exists():raise FileExistsError(RESULT)
    rankings=choices()
    if len(rankings)!=N:raise ValueError("All rankings must be committed before scoring")
    key=json.loads(KEY.read_text());cards=json.loads(PACKETS.read_text());frozen=json.loads(PLAN.read_text())
    if key["plan_hash"]!=digest_file(PLAN) or key["packets_hash"]!=digest_file(PACKETS):raise ValueError("Frozen artifacts changed")
    _,queries,labels=read_sources()
    with (ROOT/"statements.jsonl").open(encoding="utf-8") as f:
        corpus={r["_id"]:r["text"] for r in map(json.loads,f)}
    if frozen!=plan(queries,labels):raise ValueError("Frozen plan changed")
    rows=[]
    for item,choice,card,q in zip(key["answers"],rankings,cards,frozen["query_ids"]):
        if (item["query_id"]!=q or item["positives"]!=sorted(labels[q]) or card["proof_state"]!=queries[q]
                or card["options"]!=[corpus[pid] for pid in item["shown"]] or sorted(item["shown"])!=sorted(item["ranked"])):
            raise ValueError("Packet-key mismatch")
        positive=set(item["positives"])
        chat=[item["shown"][LETTERS.index(c)] for c in choice["order"]]
        row={"query_id":q}
        for name,order in (("lexical",item["ranked"]),("chat",chat)):
            ranks=[i for i,pid in enumerate(order,1) if pid in positive]
            row[name]={"mrr@10":1/min(ranks) if ranks else 0,"hit@1":int(1 in ranks),
                       "hit@10":int(bool(ranks)),"recall@10":len(ranks)/len(positive)}
        if any(row["lexical"][m]!=row["chat"][m] for m in ("hit@10","recall@10")):
            raise ValueError("Candidate membership changed")
        rows.append(row)
    summary={method:{metric:float(np.mean([row[method][metric] for row in rows])) for metric in rows[0][method]}
             for method in ("lexical","chat")}
    comparisons={metric:paired([r["chat"][metric] for r in rows],[r["lexical"][metric] for r in rows])
                 for metric in ("mrr@10","hit@1")}
    result={"plan_hash":digest_file(PLAN),"summary":summary,"comparisons":comparisons,"rows":rows}
    with RESULT.open("x") as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("prepare");sub.add_parser("score");b=sub.add_parser("batch");b.add_argument("start",type=int);b.add_argument("orders",nargs="*")
    args=parser.parse_args()
    if args.command=="prepare":prepare()
    elif args.command=="score":score()
    else:batch(args.start,args.orders)
