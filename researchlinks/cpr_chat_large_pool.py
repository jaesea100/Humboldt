"""Blinded ChatGPT reranking on BGE's top three from the 1,184-paper CPR pool.

Workflow: prepare once, append blinded rankings in order, score only when complete.
The answer key is kept separate from packets and rankings so no outcome is exposed
while judgments are made.
"""
from collections import Counter
import json
import random
import sys

import numpy as np

from blind_llm import PLAN as CHAT_PLAN, check, key, snippet
from cpr_large_pool import baseline, ranks
from cpr_replication import DIR, PLAN as CPR_PLAN, digest, load, texts
from significance import paired


OUT = DIR / "chat_large_pool"
PLAN = OUT / "plan.json"
PACKETS = OUT / "packets.json"
KEY = OUT / "key.json"
RANKINGS = OUT / "rankings.jsonl"
RESULTS = OUT / "results.json"

PROTOCOL = dict(
    sample="All 296 frozen CPR replication questions searching the shared pool of 1,184 distinct candidate papers.",
    intervention="Reorder BGE's first three candidates only; every candidate below third retains its BGE order.",
    instruction=CHAT_PLAN["instruction"],
    evaluator="ChatGPT session model, single blinded pass; no labels, paper IDs, BGE scores/ranks, field, or rationales shown.",
    primary="Chat minus BGE MRR over all 296 questions.",
    secondary="Hit@1; Hit@3 is invariant by design. Report Hit@10 and Hit@50 as invariant checks.",
    inference="Paired 95% bootstrap and two-sided sign swaps clustered by the 26 CPR fields, using significance.paired defaults.",
    decision_rule="No exclusions, retries based on outcomes, prompt changes, or optional stopping after scoring.",
    caveat="One designated target per question; other papers are unjudged and may be relevant. CPR train questions may be present in model pretraining.",
)


def save_new_or_same(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Frozen artifact changed: {path}")
        return
    with path.open("x") as f:
        json.dump(value, f, indent=2)


def prepare():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    OUT.mkdir(exist_ok=True)
    source_plan = json.loads(CPR_PLAN.read_text())
    rows, docs = load()
    items = source_plan["items"]
    for item in items:
        item["problem"] = rows[item["query_id"]]["query"]
    strings = texts(items, docs)
    scores = baseline(strings)
    ids = np.array([i for item in items for i in item["ids"]])
    if len(ids) != 1184 or len(set(ids)) != 1184 or scores.shape != (296, 1184):
        raise RuntimeError("Unexpected frozen large-pool shape")
    order_ranks = ranks(scores, ids)
    orders = np.argsort(order_ranks, axis=1)
    rng = random.Random(11702026)
    cards, answers = [], []
    for j, item in enumerate(items):
        ordered = ids[orders[j]].tolist()
        shown = ordered[:3]
        rng.shuffle(shown)
        cards.append(dict(
            question=rows[item["query_id"]]["query"][:245],
            options=[docs[p][0] + " | " + snippet(docs[p][1]) for p in shown],
        ))
        answers.append(dict(query_id=item["query_id"], field=item["field"], shown=shown, ordered=ordered))
    frozen_plan = dict(
        protocol=PROTOCOL,
        source_plan_sha256=digest(CPR_PLAN.read_text()),
        baseline_sha256=digest((DIR / "large_pool.json").read_text()),
        packet_count=len(cards),
    )
    save_new_or_same(PLAN, frozen_plan)
    save_new_or_same(PACKETS, dict(cards=cards, hash=key(cards)))
    save_new_or_same(KEY, dict(answers=answers, hash=key([frozen_plan, cards, answers])))
    print(f"Prepared {len(cards)} blinded packets across {len(set(a['field'] for a in answers))} fields.")


def read_packets():
    data=json.loads(PACKETS.read_text())
    if len(data["cards"]) != 296 or data["hash"] != key(data["cards"]):
        raise RuntimeError("Packet integrity failure")
    return data["cards"]


def choices():
    if not RANKINGS.exists():
        return []
    result=[]
    for i, line in enumerate(RANKINGS.read_text().splitlines()):
        row=json.loads(line)
        if row.get("index") != i:
            raise RuntimeError("Non-contiguous rankings")
        check(row.get("order"))
        result.append(row["order"])
    return result


def batch(start, orders):
    cards=read_packets()
    old=choices()
    if start != len(old) or start + len(orders) > len(cards):
        raise ValueError("Batch mismatch")
    for order in orders:
        check(order)
    if orders:
        with RANKINGS.open("a") as f:
            for i, order in enumerate(orders, start):
                print(json.dumps(dict(index=i, order=order)), file=f)
    done=len(old)+len(orders)
    if done == len(cards):
        return score()
    for i, card in enumerate(cards[done:done+12], done):
        print(i, card["question"], *card["options"], sep="\n")


def score():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    frozen_plan=json.loads(PLAN.read_text())
    cards=read_packets()
    answers=json.loads(KEY.read_text())
    orders=choices()
    if len(orders) != 296 or len(cards) != 296:
        raise RuntimeError("All rankings must be committed before scoring")
    if answers["hash"] != key([frozen_plan, cards, answers["answers"]]):
        raise RuntimeError("Answer-key integrity failure")
    records=[]
    for answer, choice in zip(answers["answers"], orders):
        shown=answer["shown"]
        ranked=[shown["ABC".index(c)] for c in choice] + answer["ordered"][3:]
        target=json.loads(CPR_PLAN.read_text())["items"][len(records)]["ids"][0]
        records.append(dict(
            query_id=answer["query_id"], field=answer["field"],
            bge=answer["ordered"].index(target)+1, chat=ranked.index(target)+1,
        ))
    fields=[r["field"] for r in records]
    rr=paired([1/r["chat"] for r in records], [1/r["bge"] for r in records], fields)
    top1=paired([r["chat"] == 1 for r in records], [r["bge"] == 1 for r in records], fields)
    summary=dict(
        protocol=PROTOCOL, primary_mrr=rr, hit1=top1,
        counts={m:{f"hit@{n}":sum(r[m] <= n for r in records) for n in (1,3,10,50)} for m in ("bge","chat")},
        gains=sum(r["chat"] < r["bge"] for r in records),
        losses=sum(r["chat"] > r["bge"] for r in records),
        unchanged=sum(r["chat"] == r["bge"] for r in records),
        fields=dict(Counter(fields)), rows=records,
    )
    with RESULTS.open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("rows","fields","protocol")}, indent=2))


if __name__ == "__main__":
    command=sys.argv[1]
    if command == "prepare":
        prepare()
    elif command == "batch":
        batch(int(sys.argv[2]), sys.argv[3:])
    elif command == "score":
        score()
    else:
        raise SystemExit("Use prepare, batch START [ORDERS...], or score")
