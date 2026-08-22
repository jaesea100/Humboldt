#!/usr/bin/env python3
"""
build_gold_review_sheet.py — turn seed queries + live /query candidate pools into a
shareable, multi-annotator xlsx for the human gold-benchmark review.

Why this exists (see docs/decisions/RETRIEVAL_TESTING_what_why_how_2026-07-13.md):
every retrieval test to date (stress suite, blind A/B, domain-cap A/B, recall probe,
injection gate) has been judged against an LLM proxy or a narrow 28-query set, and the
project has twice found those proxies untrustworthy. The gold benchmark replaces proxy
judging with a small HUMAN-labeled set carrying the one distinction the whole product
turns on — `relevant` (topically on point) vs `mechanism_match` (same abstract mechanism,
cross-domain). This script only *builds the sheet and fills the candidate pools from the
live retriever*; it never writes a label. Humans label; no LLM (Claude included) produces
a gold label (roadmap §4 guardrail).

Pipeline:
    seed queries (data/runs/gold_seed_queries_*.json)
      -> POST /query per query (top_k), the exact pool the app surfaces
        -> xlsx with Instructions / Review / Reliability tabs, yellow human-edit columns
          -> [humans annotate] -> scripts/gold_sheet_to_json.py -> eval_mechanism_metrics.py

Usage:
    # live pools from a running server (see memory: puzzle-local-server-run):
    ~/puzzle-venv/bin/python scripts/build_gold_review_sheet.py \
        --seeds data/runs/gold_seed_queries_2026-07-06.json \
        --server http://localhost:8000 --top-k 20 \
        --out data/runs/gold_review_batch1_2026-07-13.xlsx

    # structure-only preview, no server (example rows so you can eyeball the layout):
    ~/puzzle-venv/bin/python scripts/build_gold_review_sheet.py --template \
        --out data/runs/gold_review_template.xlsx

    # if PUZZLE_REQUIRE_AUTH=on, pass a Supabase bearer token:
    ... --token "$SUPABASE_JWT"
"""
import os
import sys
import json
import argparse
import datetime as dt

import requests
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

# ---- styling ---------------------------------------------------------------
CTX_FILL   = PatternFill("solid", fgColor="EAEAEA")   # grey: machine-provided context
EDIT_FILL  = PatternFill("solid", fgColor="FFF3B0")   # yellow: human edits go here
BANNER_FILL= PatternFill("solid", fgColor="1F3A5F")   # dark banner for query headers
HEAD_FILL  = PatternFill("solid", fgColor="2E2E2E")
WHITE      = Font(color="FFFFFF", bold=True)
BOLD       = Font(bold=True)
WRAP       = Alignment(wrap_text=True, vertical="top")
TOP        = Alignment(vertical="top")
THIN       = Side(style="thin", color="CCCCCC")
BORDER     = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

# Context columns come from the retriever; edit columns are the human's job.
CTX_COLS  = ["rank", "paper_id", "domain", "mechanism_family", "fused_score",
             "score_p2", "score_p3", "title", "abstract"]
EDIT_COLS = ["is_cross_domain", "relevant", "mechanism_match", "mechanism_weight",
             "annotator_id", "notes"]
ALL_COLS  = CTX_COLS + EDIT_COLS

COL_WIDTH = {
    "rank": 6, "paper_id": 14, "domain": 16, "mechanism_family": 22,
    "fused_score": 11, "score_p2": 9, "score_p3": 9, "title": 44, "abstract": 70,
    "is_cross_domain": 15, "relevant": 11, "mechanism_match": 16,
    "mechanism_weight": 16, "annotator_id": 13, "notes": 40,
}


def fetch_pool(server, query, top_k, token):
    """Hit the live /query endpoint and return its ranked results (the exact pool the app shows)."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.post(f"{server.rstrip('/')}/query",
                      json={"query": query, "top_k": top_k},
                      headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()


def _template_pool(top_k):
    """Two example rows so --template shows the layout without a server."""
    return {"results": [
        {"paper_id": "W_EXAMPLE_1", "domain": "ecology", "mechanism_family": "threshold_driven_failure",
         "score": 0.47, "score_p2": 0.44, "score_p3": 0.71,
         "title": "(example) Trophic collapse past a grazing threshold",
         "abstract": "Example abstract — real rows are filled from the live retriever."},
        {"paper_id": "W_EXAMPLE_2", "domain": "materials_science", "mechanism_family": "cascading_amplification",
         "score": 0.45, "score_p2": 0.0, "score_p3": 0.69,
         "title": "(example) Microcrack coalescence and brittle fracture",
         "abstract": "Example abstract — a plausible mechanism-match to eyeball is_cross_domain / mechanism_match."},
    ][:max(1, min(2, top_k))]}


def build(seeds, server, top_k, token, out, template):
    wb = Workbook()

    # ---- Instructions tab --------------------------------------------------
    ins = wb.active
    ins.title = "Instructions"
    _write_instructions(ins, top_k, server, template)

    # ---- Rubric & Examples tab (keep open as reference while labeling) ------
    _write_rubric(wb.create_sheet("Rubric & Examples"))

    # ---- Review tab --------------------------------------------------------
    rev = wb.create_sheet("Review")
    dv_yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    dv_w  = DataValidation(type="list", formula1='"0,1,2,3,4,5"', allow_blank=True)
    rev.add_data_validation(dv_yn)
    rev.add_data_validation(dv_w)

    row = 1
    n_candidates = 0
    per_query_counts = []
    for q in seeds:
        qid  = q.get("query_id", "?")
        hint = q.get("mechanism_family_hint", "")
        desc = q.get("mechanism_description", "")

        # banner row spanning all columns
        rev.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(ALL_COLS))
        c = rev.cell(row=row, column=1,
                     value=f"{qid}  ·  hint: {hint}  ·  QUERY: {desc}")
        c.fill = BANNER_FILL; c.font = WHITE; c.alignment = WRAP
        rev.row_dimensions[row].height = 34
        row += 1

        # header row
        for j, col in enumerate(ALL_COLS, start=1):
            hc = rev.cell(row=row, column=j, value=col)
            hc.font = WHITE; hc.fill = HEAD_FILL; hc.alignment = TOP; hc.border = BORDER
        row += 1

        # candidate pool
        if template:
            data = _template_pool(top_k)
        else:
            data = fetch_pool(server, desc, top_k, token)
        results = data.get("results", [])
        per_query_counts.append((qid, len(results)))
        for rank, res in enumerate(results, start=1):
            n_candidates += 1
            ctx = {
                "rank": rank,
                "paper_id": res.get("paper_id", ""),
                "domain": res.get("domain", ""),
                "mechanism_family": res.get("mechanism_family", ""),
                "fused_score": res.get("score"),
                "score_p2": res.get("score_p2"),
                "score_p3": res.get("score_p3"),
                "title": res.get("title", ""),
                "abstract": (res.get("abstract", "") or "")[:1500],
            }
            for j, col in enumerate(ALL_COLS, start=1):
                cell = rev.cell(row=row, column=j, value=ctx.get(col, ""))
                cell.border = BORDER
                cell.alignment = WRAP if col in ("title", "abstract", "notes") else TOP
                cell.fill = CTX_FILL if col in CTX_COLS else EDIT_FILL
            # attach dropdowns to the edit columns of this row
            _apply_dv(rev, dv_yn, dv_w, row)
            row += 1
        row += 1  # blank spacer between queries

    for col in ALL_COLS:
        rev.column_dimensions[get_column_letter(ALL_COLS.index(col) + 1)].width = COL_WIDTH[col]
    rev.freeze_panes = "A1"

    # ---- Reliability tab ---------------------------------------------------
    _write_reliability(wb.create_sheet("Reliability"), seeds)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    wb.save(out)
    print(f"Wrote {out}")
    print(f"  queries: {len(seeds)}   candidate rows: {n_candidates}")
    for qid, n in per_query_counts:
        print(f"    {qid}: {n}")
    return out


def _apply_dv(ws, dv_yn, dv_w, row):
    base = len(CTX_COLS)  # edit columns start right after context columns
    # is_cross_domain, relevant, mechanism_match -> yes/no ; mechanism_weight -> 0..5
    for offset in (0, 1, 2):
        dv_yn.add(ws.cell(row=row, column=base + 1 + offset))
    dv_w.add(ws.cell(row=row, column=base + 4))


def _write_instructions(ws, top_k, server, template):
    ws.column_dimensions["A"].width = 112
    H, B, N = "H", "B", "N"   # heading / bold / normal
    lines = [
        (H, "Puzzle — Gold Benchmark Manual Review  ·  READ THIS FULLY BEFORE LABELING"),
        (N, ""),
        (N, "This benchmark is done by TWO people. It only works if you both apply the SAME bar. Read this"),
        (N, "tab, then keep the 'Rubric & Examples' tab open beside you while you work. ~1 hour each."),
        (N, ""),

        (H, "1 · THE ONE THING TO GET RIGHT"),
        (N, "Puzzle's job is to find papers that share a query's underlying CAUSAL STRUCTURE, even from a"),
        (N, "totally different field. So the make-or-break judgment is one distinction:"),
        (B, "     relevant  = is this paper even in the right ballpark / a real system? (a LOW bar)"),
        (B, "     mechanism_match = does it have the SAME abstract cause-and-effect shape as the query,"),
        (B, "                       ignoring subject matter entirely? (the STRICT, load-bearing bar)"),
        (N, "A paper can be relevant=yes but mechanism_match=no — right topic, wrong structure. Marking"),
        (N, "those correctly is the single most valuable thing you do here. When in doubt about the task,"),
        (N, "re-read this box and the worked examples on the Rubric tab."),
        (N, ""),

        (H, "2 · WHAT TO FILL (yellow columns only — grey is the system's, never edit it)"),
        (B, "  is_cross_domain (yes/no) — soft tag, least important. 'no' ONLY if this paper's field is"),
        (N, "      the single most obvious home for this mechanism; otherwise 'yes'. Don't agonize over it."),
        (B, "  relevant (yes/no) — low bar. 'no' = off-topic noise, or a pure method/review paper with no"),
        (N, "      actual described mechanism. Everything plausibly on-topic = 'yes'."),
        (B, "  mechanism_match (yes/no) — THE column. See the Rubric's decision rule + the skeleton test."),
        (B, "  mechanism_weight (0-5) — ONLY if mechanism_match=yes. Use the Rubric's 1-5 scale. 0/blank if no."),
        (B, "  annotator_id — your initials (pick one and use it everywhere, e.g. 'JC'). Every row you touch."),
        (B, "  notes — one short phrase on WHY, especially for 'relevant-yes / mechanism-no' and for anything"),
        (N, "      you found hard. This is what we read when the two of you disagree."),
        (N, ""),

        (H, "3 · RULES THAT KEEP US CONSISTENT (both of you, every row)"),
        (N, "  a. Judge each paper on its OWN merits — not better/worse than its neighbors in the block."),
        (N, "  b. Judge from the abstract as written. Don't assume content that isn't there; don't use outside"),
        (N, "     knowledge of the paper. If the abstract doesn't show the mechanism, it doesn't count."),
        (N, "  c. Ignore the scores. fused_score / score_p2 / score_p3 are grey CONTEXT. Deciding a label from"),
        (N, "     the model's own confidence defeats the whole test. Judge first; peek only to sanity-check."),
        (N, "  d. IF YOU GENUINELY CAN'T TELL: leave the three judgment cells BLANK and write 'unsure: <why>'"),
        (N, "     in notes. A blank is useful data; a coin-flip guess quietly corrupts the benchmark."),
        (N, "  e. yes/no and 0-5 cells have dropdowns — use them so spellings/values stay uniform."),
        (N, ""),

        (H, "4 · TWO-PERSON WORKFLOW (do these steps in order — this is the cohesion part)"),
        (B, "  STEP 1 — each work in your OWN COPY of this file."),
        (N, "     Save two copies now: gold_review_batch1_2026-07-13__<initials>.xlsx, one per person. You each"),
        (N, "     label in your own copy; that keeps the overlap labels blind (you can't see each other's)."),
        (B, "  STEP 2 — CALIBRATE together before splitting the work."),
        (N, "     Both independently label query s01 (all rows) in your own copy. Then sit together and compare"),
        (N, "     row by row. Every place you differ, talk it out and agree WHY. This 15-min step is what stops"),
        (N, "     the other 11 queries from drifting apart. Fix your s01 rows to reflect the agreed reading."),
        (B, "  STEP 3 — split the remaining queries."),
        (N, "     Person 1 takes s02–s06, Person 2 takes s07–s11 (or however you divide s02–s12). Label only"),
        (N, "     your own queries; leave the others blank in your copy."),
        (B, "  STEP 4 — both label EVERY query on the 'Reliability' tab, independently, in your own copies."),
        (N, "     These are the overlap we use to measure how well you two agree (Cohen's kappa). Don't peek"),
        (N, "     at each other's answers on these."),
        (N, ""),

        (H, "5 · WHEN YOU'RE DONE"),
        (N, "     Hand back BOTH filled copies. We run:"),
        (N, "       scripts/gold_sheet_to_json.py --xlsx <copy> --metrics    (P@k / mechanism-P@k / MAP per copy)"),
        (N, "       scripts/gold_sheet_to_json.py --xlsx <copyA> --compare <copyB>   (your agreement / kappa)"),
        (N, ""),
        (N, (f"Source: candidate pools = live POST {server}/query, top_k={top_k}."
             if not template else "Source: TEMPLATE mode — rows are examples, not real retrieval output.")),
        (N, f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}.  Schema: EVAL_SCHEMA_gold_benchmark_2026-07-06.md."),
    ]
    for i, (kind, text) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if kind == H:
            c.font = Font(bold=True, size=13 if i == 1 else 12, color="1F3A5F")
        elif kind == B:
            c.font = Font(bold=True)


def _write_rubric(ws):
    """Quick-reference decision rules, the 0-5 weight scale, and worked examples. Meant to stay
    open beside the Review tab so both annotators anchor to the same bar."""
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 92
    r = 1

    def head(t):
        nonlocal r
        c = ws.cell(row=r, column=1, value=t); c.font = Font(bold=True, size=12, color="1F3A5F")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2); r += 1

    def kv(k, v, bold_k=True):
        nonlocal r
        ck = ws.cell(row=r, column=1, value=k); ck.alignment = Alignment(wrap_text=True, vertical="top")
        if bold_k: ck.font = BOLD
        cv = ws.cell(row=r, column=2, value=v); cv.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1

    def gap():
        nonlocal r
        r += 1

    head("mechanism_match — the decision rule")
    kv("Skeleton test:",
       "Write the QUERY as a bare 'X drives Y via Z' sentence with the nouns stripped out (e.g. "
       "'slow input accumulates with no visible effect → crosses a threshold → sudden irreversible flip'). "
       "Do the same for the PAPER. If the two skeletons match once you ignore the subject matter, it's a "
       "mechanism_match = yes. If only the words/topic overlap but the skeleton differs, it's NO.")
    kv("Say YES when:", "same causal shape / same dynamics, regardless of field (biology vs finance vs materials).")
    kv("Say NO when:", "same topic or keywords but a different causal shape; or a method/algorithm/review paper "
                       "that describes a technique rather than a mechanism that happens in a system.")
    kv("Common trap:", "shared vocabulary ('threshold', 'network', 'cascade', 'optimization') does NOT make a "
                       "match — those words appear in many different structures. Judge the structure, not the word.")
    gap()

    head("mechanism_weight — 0 to 5 (only when mechanism_match = yes)")
    kv("5", "Textbook cross-domain analogy: DIFFERENT field, structurally identical, genuinely illuminating — "
            "the kind of hit that would make a researcher rethink their own problem.")
    kv("4", "Strong: clearly the same structure, different field, useful — just short of striking.")
    kv("3", "Solid but partial: same core structure with a caveat (an element differs/weaker), OR same structure "
            "but same/near field so it's less surprising.")
    kv("2", "Weak: structure overlaps loosely; a reasonable person could argue it either way.")
    kv("1", "Technically the same structure but trivial, obvious, or uninformative.")
    kv("0 / blank", "Not a mechanism match (mechanism_match = no).")
    gap()

    head("Worked examples — illustrative only (NOT labels on real corpus papers)")
    kv("QUERY (s01):", "'A system absorbs stress with little visible change until a critical threshold, then "
                       "transitions abruptly and irreversibly to a failed state.'  Skeleton: hidden accumulation "
                       "→ threshold → sudden irreversible failure.")
    kv("Ex. A ✔ w=5",
       "Ecology — 'gradual nutrient loading tips a clear lake abruptly into a turbid algal state.' Different "
       "field, identical tipping-point structure → relevant=yes, mechanism_match=YES, weight=5, cross_domain=yes.")
    kv("Ex. B ✔ w=4",
       "Materials — 'cyclic loading grows a fatigue crack invisibly, then the part fractures suddenly.' Same "
       "hidden-accumulation-then-sudden-failure shape → mechanism_match=YES, weight=4.")
    kv("Ex. C ✘ w=0",
       "Mech. eng. — 'a topology-optimization algorithm minimizes compliance under a volume constraint.' Shares "
       "'structural' vocabulary but it's an optimization METHOD, not a load-then-tip mechanism → relevant maybe, "
       "mechanism_match=NO. This false positive is exactly what we must catch.")
    kv("Ex. D ✘ w=0",
       "Neuroscience — 'neurons gradually shift their firing threshold to adapt to input.' Gradual change but NO "
       "sudden irreversible failure — the skeleton only half-matches → relevant=yes, mechanism_match=NO "
       "(note: 'gradual only, no collapse').")
    for row_i in range(1, r):
        ws.row_dimensions[row_i].height = None  # let wrap auto-size where the client supports it


def _write_reliability(ws, seeds):
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 26
    ws.column_dimensions["C"].width = 70
    ws.cell(row=1, column=1, value="Reliability — double-label these queries").font = Font(bold=True, size=12)
    ws.cell(row=2, column=1, value=(
        "STEP 4 of the workflow. Both annotators independently label EVERY candidate under the query_ids "
        "below (~20% of the set) — each in your OWN copy of the file, without looking at the other's "
        "answers. We compute Cohen's kappa on this overlap (gold_sheet_to_json.py --compare) to report how "
        "reliable the labels themselves are. Label them on the Review tab as normal; just be sure you both "
        "cover exactly these, each using your own annotator_id.")).alignment = WRAP
    ws.row_dimensions[2].height = 60
    for j, h in enumerate(["query_id", "mechanism_family_hint", "mechanism_description"], start=1):
        c = ws.cell(row=4, column=j, value=h); c.font = WHITE; c.fill = HEAD_FILL
    # every 5th query, at least one, capped for small sets
    overlap = seeds[::5] or seeds[:1]
    for i, q in enumerate(overlap, start=5):
        ws.cell(row=i, column=1, value=q.get("query_id", ""))
        ws.cell(row=i, column=2, value=q.get("mechanism_family_hint", ""))
        c = ws.cell(row=i, column=3, value=q.get("mechanism_description", "")); c.alignment = WRAP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="data/runs/gold_seed_queries_2026-07-06.json",
                    help="seed queries JSON (EVAL_SCHEMA §4 format)")
    ap.add_argument("--server", default=os.getenv("PUZZLE_SERVER", "http://localhost:8000"))
    ap.add_argument("--top-k", type=int, default=20, help="candidates per query to review")
    ap.add_argument("--token", default=os.getenv("SUPABASE_JWT"), help="bearer token if auth is on")
    ap.add_argument("--out", default=f"data/runs/gold_review_{dt.date.today():%Y-%m-%d}.xlsx")
    ap.add_argument("--template", action="store_true", help="layout preview, no server call")
    ap.add_argument("--limit", type=int, default=0, help="only the first N seed queries (0 = all)")
    args = ap.parse_args()

    with open(args.seeds) as f:
        seeds = json.load(f)["queries"]
    if args.limit:
        seeds = seeds[:args.limit]

    build(seeds, args.server, args.top_k, args.token, args.out, args.template)


if __name__ == "__main__":
    main()
