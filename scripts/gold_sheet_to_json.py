#!/usr/bin/env python3
"""
gold_sheet_to_json.py — convert a filled gold-review .xlsx back into the gold-benchmark
JSON schema (EVAL_SCHEMA_gold_benchmark_2026-07-06.md §1), then optionally print the
IR / mechanism metrics over it.

This is the other half of build_gold_review_sheet.py. It reads ONLY the human-filled
columns to build gold_links; the machine context columns are used only to recover
paper_id / domain / the retriever's rank order (so P@k / NDCG can be computed against
the exact order the app returned). No labels are invented here.

Usage:
    # 1) convert a filled sheet to gold JSON:
    ~/puzzle-venv/bin/python scripts/gold_sheet_to_json.py \
        --xlsx data/runs/gold_review_batch1_2026-07-13.xlsx \
        --out  data/runs/gold_labeled_batch1.json

    # 2) same, plus print metrics (uses the recorded rank order as the prediction):
    ~/puzzle-venv/bin/python scripts/gold_sheet_to_json.py \
        --xlsx data/runs/gold_review_batch1_2026-07-13.xlsx --metrics --k 5 10
"""
import os
import sys
import json
import argparse

from openpyxl import load_workbook

CTX_COLS  = ["rank", "paper_id", "domain", "mechanism_family", "fused_score",
             "score_p2", "score_p3", "title", "abstract"]
EDIT_COLS = ["is_cross_domain", "relevant", "mechanism_match", "mechanism_weight",
             "annotator_id", "notes"]
ALL_COLS  = CTX_COLS + EDIT_COLS


def _yn(v):
    s = str(v or "").strip().lower()
    if s in ("yes", "y", "true", "1"):
        return True
    if s in ("no", "n", "false", "0"):
        return False
    return None


def _weight(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def parse(xlsx):
    """Walk the Review tab: banner rows open a query; candidate rows carry labels.

    Returns {query_id: {"mechanism_family_hint", "mechanism_description",
                        "ranked_ids": [...], "gold_links": [...]}} preserving rank order.
    """
    wb = load_workbook(xlsx, data_only=True)
    if "Review" not in wb.sheetnames:
        sys.exit(f"{xlsx}: no 'Review' sheet — is this a gold review workbook?")
    ws = wb["Review"]

    queries = {}
    cur = None       # current query_id
    header_seen = False
    for row in ws.iter_rows(values_only=True):
        first = row[0]
        # banner rows look like "q01  ·  hint: ...  ·  QUERY: ..."
        if isinstance(first, str) and "QUERY:" in first and "·" in first:
            qid = first.split("·", 1)[0].strip()
            hint = ""
            if "hint:" in first:
                hint = first.split("hint:", 1)[1].split("·", 1)[0].strip()
            desc = first.split("QUERY:", 1)[1].strip()
            cur = qid
            queries[cur] = {"query_id": qid, "mechanism_family_hint": hint,
                            "mechanism_description": desc, "ranked_ids": [], "gold_links": []}
            header_seen = False
            continue
        if first == "rank":   # the per-query header row
            header_seen = True
            continue
        if cur is None or not header_seen:
            continue
        rec = dict(zip(ALL_COLS, row))
        pid = (rec.get("paper_id") or "").strip() if isinstance(rec.get("paper_id"), str) else rec.get("paper_id")
        if not pid:
            continue  # spacer/blank row -> end of this block's candidates
        queries[cur]["ranked_ids"].append(pid)
        mech = _yn(rec.get("mechanism_match"))
        link = {
            "paper_id": pid,
            "domain": rec.get("domain") or "",
            "is_cross_domain": _yn(rec.get("is_cross_domain")),
            "relevant": _yn(rec.get("relevant")),
            "mechanism_match": mech,
            "mechanism_weight": _weight(rec.get("mechanism_weight")) if mech else 0,
            "annotator_id": (rec.get("annotator_id") or ""),
            "notes": (rec.get("notes") or ""),
        }
        # only keep rows a human actually touched (any of the three judgments set)
        if link["is_cross_domain"] is not None or link["relevant"] is not None or mech is not None:
            queries[cur]["gold_links"].append(link)
    return queries


def to_gold_records(queries):
    """Emit the EVAL_SCHEMA §1 record list (drops the internal ranked_ids helper)."""
    out = []
    for q in queries.values():
        out.append({
            "query_id": q["query_id"],
            "mechanism_description": q["mechanism_description"],
            "source_abstract": None,
            "mechanism_family_hint": q["mechanism_family_hint"],
            "gold_links": q["gold_links"],
        })
    return out


def run_metrics(queries, ks):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import eval_mechanism_metrics as M

    print(f"\n{'query':<8} {'labeled':>7} " + " ".join(f"P@{k:<3} mP@{k:<3}" for k in ks))
    agg = {f"p@{k}": [] for k in ks}
    agg.update({f"mp@{k}": [] for k in ks})
    agg["map"] = []
    for q in queries.values():
        ranked = q["ranked_ids"]
        gold = {l["paper_id"] for l in q["gold_links"] if l["relevant"]}
        mech = {l["paper_id"] for l in q["gold_links"] if l["mechanism_match"]}
        weight = {l["paper_id"]: l["mechanism_weight"] for l in q["gold_links"] if l["mechanism_match"]}
        cells = []
        for k in ks:
            p = M.precision_at_k(ranked, gold, k)
            mp = M.mechanism_precision_at_k(ranked, mech, k)
            agg[f"p@{k}"].append(p); agg[f"mp@{k}"].append(mp)
            cells.append(f"{p:<4.2f} {mp:<5.2f}")
        agg["map"].append(M.average_precision(ranked, gold))
        # mechanism NDCG at the largest k (graded)
        _ = M.mechanism_ndcg_at_k(ranked, weight, max(ks))
        print(f"{q['query_id']:<8} {len(q['gold_links']):>7} " + " ".join(cells))

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0
    print("\nAggregate (mean over queries):")
    for k in ks:
        print(f"  P@{k}={mean(agg[f'p@{k}']):.3f}   mechanism_P@{k}={mean(agg[f'mp@{k}']):.3f}")
    print(f"  MAP={mean(agg['map']):.3f}")
    print("\n(Relevance = human `relevant`; mechanism_* = human `mechanism_match` subset. "
          "Prediction order = the retriever's recorded rank. Add a second annotator's sheet "
          "and use eval_mechanism_metrics.cohen_kappa for inter-annotator agreement.)")


def run_compare(xlsx_a, xlsx_b):
    """Inter-annotator agreement between two filled copies, on the rows BOTH labeled.

    Aligns on (query_id, paper_id) and reports raw agreement + Cohen's kappa separately for the
    `relevant` and `mechanism_match` judgments — the two that carry the metrics. This is how the
    Reliability-tab overlap is scored (EVAL_SCHEMA §B.2)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from eval_mechanism_metrics import cohen_kappa

    qa, qb = parse(xlsx_a), parse(xlsx_b)

    def index(queries):
        idx = {}
        for qid, q in queries.items():
            for l in q["gold_links"]:
                idx[(qid, l["paper_id"])] = l
        return idx

    ia, ib = index(qa), index(qb)
    shared = sorted(set(ia) & set(ib))
    if not shared:
        sys.exit("No candidate rows labeled in BOTH files — the two annotators share no overlap yet. "
                 "Make sure both labeled the Reliability-tab queries.")

    print(f"Overlap: {len(shared)} candidate rows labeled in both\n  A={xlsx_a}\n  B={xlsx_b}\n")
    for field in ("relevant", "mechanism_match"):
        a_lab, b_lab, usable = [], [], 0
        for key in shared:
            va, vb = ia[key][field], ib[key][field]
            if va is None or vb is None:   # one annotator left it blank -> not a pair
                continue
            a_lab.append("Y" if va else "N"); b_lab.append("Y" if vb else "N"); usable += 1
        if usable == 0:
            print(f"{field:<16}: no comparable pairs (blanks on one side)"); continue
        agree = sum(1 for x, y in zip(a_lab, b_lab) if x == y) / usable
        kappa = cohen_kappa(a_lab, b_lab)
        flag = "  ⚠ below 0.6 — reconcile the guideline before trusting these labels" if kappa < 0.6 else ""
        print(f"{field:<16}: n={usable:<4} raw agreement={agree:5.1%}   Cohen's kappa={kappa:.3f}{flag}")
    print("\n(kappa ≥ 0.6 substantial, ≥ 0.8 near-ideal. Low kappa means the two of you are reading the "
          "task differently — align on the Rubric's decision rule and re-label, don't average.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", help="write gold JSON here (EVAL_SCHEMA §1 records)")
    ap.add_argument("--metrics", action="store_true", help="print P@k / mechanism-P@k / MAP")
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10], help="cutoffs for --metrics")
    ap.add_argument("--compare", metavar="XLSX_B",
                    help="second annotator's copy — report inter-annotator agreement / Cohen's kappa vs --xlsx")
    args = ap.parse_args()

    if args.compare:
        run_compare(args.xlsx, args.compare)
        return

    queries = parse(args.xlsx)
    n_links = sum(len(q["gold_links"]) for q in queries.values())
    print(f"Parsed {len(queries)} queries, {n_links} labeled candidate rows from {args.xlsx}")

    if args.out:
        records = to_gold_records(queries)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"queries": records}, f, indent=2)
        print(f"Wrote gold JSON -> {args.out}")

    if args.metrics:
        if n_links == 0:
            sys.exit("No labeled rows yet — fill the yellow columns first.")
        run_metrics(queries, args.k)


if __name__ == "__main__":
    main()
