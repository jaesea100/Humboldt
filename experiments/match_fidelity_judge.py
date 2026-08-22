"""
match_fidelity_judge.py — Does the engine's "STRONG" actually mean a GOOD cross-domain match?

WHY THIS EXISTS
  Offline metrics (cliff, family-hit, cross-domain yield, stability) have not predicted the only
  ground truth we have: expert replies. Expert A and Expert B both scored STRONG offline and both
  came back "missed". So we cannot currently tell a good match from a bad one without emailing a
  professor. This script replaces the lossy proxy with a content-level judge: an LLM acting as a
  skeptical domain expert reads the researcher's QUESTION and the MATCHED paper and rates whether
  they share the SAME CAUSAL MECHANISM (not just topic/vocabulary) and whether it is ACTIONABLE.

  It is NOT assumed correct. Step 1 CALIBRATES it on the two known-bad cases (Expert A capillary,
  Expert B SK-channels): the judge MUST rate those not-GOOD, or it is declared invalid and the
  hit-rate is not to be trusted. Step 2 scores the whole final10 and reports the GOOD-rate, split by
  what the engine's own pre-screen said (STRONG vs WEAK) — i.e. does engine-STRONG predict judge-GOOD?

LIMITATION (stated honestly)
  We only have each match's TITLE + the engine's own claimed shared_structure (no abstracts stored in
  final10.json). The judge therefore evaluates whether the engine's BRIDGE CLAIM holds for the titled
  paper — which is exactly what a human reviewer did for the two replies. If `abstract` is present in
  the input it is included and the judgment is stronger. An LLM judge can share the surface-vs-structure
  blind spot; calibration (step 1) is the guard against trusting it blindly.

USAGE (needs DEEPSEEK_API_KEY in .env — same client the server uses):
  venv/bin/python experiments/match_fidelity_judge.py --final10 final10.json --out experiments/judge

OUTPUTS
  <out>.json   per-match judgments (raw)
  <out>.md     calibration result + GOOD-rate table (engine-STRONG vs engine-WEAK)

Version Log
  1.0  2026-06-28  Claude (Cowork)  Initial. DeepSeek (deepseek-chat, temp 0, strict JSON) as a
                   skeptical mechanism-fidelity judge. Two-step: calibrate on Expert A+Expert B
                   (must be not-GOOD) then score final10 and stratify GOOD-rate by engine pre-screen.
  1.2  2026-08-22  Anonymised for the public repository: the two calibration cases were
                   named researchers who replied privately to outreach. They are now
                   "Expert A" / "Expert B". Behaviour is unchanged — CALIBRATION_BAD is
                   matched against whatever names appear in the input JSON, so update your
                   local final10.json to match if you re-run this.
  1.1  2026-07-05  Claude (Cowork)  Judge-verdict flywheel (PLAN_representation_diagnostics_and_
                   judge_flywheel §4): every judge_one() call appends a structured record (query,
                   candidate, MAC sim/rank if the caller provides them, full verdict + rationale,
                   timestamp, model) to an append-only SQLite log. This is future distillation
                   training data (positives = GOOD, hard negatives = REJECT-on-high-MAC), not just
                   logging. Disable with PUZZLE_JUDGE_LOG=off; path via PUZZLE_JUDGE_LOG_PATH
                   (default data/judge_verdicts.sqlite). Logging failures never break a judge call.
"""

import os, json, argparse, sys, sqlite3, datetime, threading
from openai import OpenAI
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception:
    pass

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"
VERDICTS = {"GOOD", "WEAK", "BAD"}

# ── Judge-verdict flywheel log (plan §4). Append-only; callers may pass optional rec keys
#    paper_id / mac_similarity / mac_rank to enrich the record. ──
_LOG_PATH = os.getenv("PUZZLE_JUDGE_LOG_PATH",
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "data", "judge_verdicts.sqlite"))
_LOG_LOCK = threading.Lock()
_LOG_DDL = """CREATE TABLE IF NOT EXISTS judge_verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model TEXT NOT NULL,
    query TEXT,
    field TEXT,
    paper_id TEXT,
    match_title TEXT,
    match_domain TEXT,
    mac_similarity REAL,
    mac_rank INTEGER,
    verdict TEXT,
    same_mechanism INTEGER,
    actionable INTEGER,
    surface_vocabulary_only INTEGER,
    mechanism_in_question TEXT,
    mechanism_in_paper TEXT,
    reason TEXT,
    caller TEXT
)"""


def _log_verdict(rec, data):
    if os.getenv("PUZZLE_JUDGE_LOG", "on").lower() in ("off", "0", "false"):
        return
    try:
        with _LOG_LOCK:
            con = sqlite3.connect(_LOG_PATH, timeout=10)
            try:
                con.execute(_LOG_DDL)
                svo = data.get("surface_vocabulary_only")
                con.execute(
                    "INSERT INTO judge_verdicts (ts, model, query, field, paper_id, match_title, "
                    "match_domain, mac_similarity, mac_rank, verdict, same_mechanism, actionable, "
                    "surface_vocabulary_only, mechanism_in_question, mechanism_in_paper, reason, caller) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (datetime.datetime.now(datetime.timezone.utc).isoformat(), MODEL,
                     rec.get("question", ""), rec.get("field", ""),
                     str(rec["paper_id"]) if rec.get("paper_id") is not None else None,
                     rec.get("match_title", ""), rec.get("match_domain", ""),
                     rec.get("mac_similarity"), rec.get("mac_rank"),
                     data.get("verdict"), data.get("same_mechanism"), data.get("actionable"),
                     None if svo is None else int(bool(svo)),
                     data.get("mechanism_in_question", ""), data.get("mechanism_in_paper", ""),
                     data.get("reason", ""), rec.get("caller", os.path.basename(sys.argv[0] or ""))))
                con.commit()
            finally:
                con.close()
    except Exception as e:
        print(f"  [judge-log] non-fatal: could not log verdict ({e})", file=sys.stderr)

# The two known-bad cases (expert replies). The judge must NOT rate either GOOD, or it is invalid.
CALIBRATION_BAD = {"Expert A", "Expert B"}

JUDGE_SYSTEM = (
    "You are a skeptical senior researcher in the SAME field as the person who asked the question. "
    "You are shown that person's research question and ONE paper from a different field that a "
    "discovery tool proposed as a deep structural analogy, plus the tool's claim about the shared "
    "structure. Your job is to decide whether the two genuinely share the SAME CAUSAL MECHANISM — "
    "the same cause-and-effect structure — or whether the apparent match is only shared vocabulary / "
    "topic (e.g. both mention 'flow' or 'threshold' but the actual mechanism differs). Shared words "
    "are NOT a match. Be rigorous and skeptical: most cross-field analogies are surface-level. Do not "
    "treat the tool's shared_structure claim as authoritative — judge whether it is actually true. "
    "Then decide whether the analogy is ACTIONABLE: would it plausibly change a hypothesis, method, or "
    "framing in the researcher's own current work, beyond a generic 'interesting parallel'."
)

JUDGE_INSTRUCTIONS = (
    "Return ONLY a JSON object with EXACTLY these keys:\n"
    '  "mechanism_in_question": short phrase naming the causal mechanism of the QUESTION\n'
    '  "mechanism_in_paper": short phrase naming the causal mechanism of the matched PAPER\n'
    '  "same_mechanism": integer 0-3 (0=unrelated, 1=loose, 2=partial, 3=clearly the same causal structure)\n'
    '  "surface_vocabulary_only": true or false (is the apparent match driven by shared words, not structure?)\n'
    '  "actionable": integer 0-3 (0=no, 3=would clearly inform their current hypothesis/method/framing)\n'
    '  "verdict": one of "GOOD", "WEAK", "BAD"\n'
    '  "reason": one or two sentences, naming the mechanisms in both fields\n'
    "Rule of thumb: verdict GOOD requires same_mechanism>=3 AND actionable>=2 AND surface_vocabulary_only=false. "
    "verdict BAD if same_mechanism<=1 OR surface_vocabulary_only=true. Otherwise WEAK."
)


def build_inputs_from_final10(path):
    recs = []
    for p in json.load(open(path)):
        bc = p.get("best_cross") or {}
        if not bc:
            continue
        recs.append({
            "name": p["name"], "field": p.get("field", ""),
            "question": p.get("query", ""),
            "engine_prescreen": p.get("gate_a_prescreen", ""),
            "match_title": bc.get("title", ""), "match_domain": bc.get("domain", ""),
            "engine_family": bc.get("family", ""),
            "engine_shared_structure": bc.get("shared_structure", ""),
            "abstract": bc.get("abstract", ""),     # optional; absent in final10.json
            "doi": bc.get("doi", ""),
            "is_calibration": p["name"] in CALIBRATION_BAD,
        })
    return recs


def judge_one(rec):
    user = (
        f"RESEARCHER FIELD: {rec['field']}\n"
        f"RESEARCHER QUESTION: {rec['question']}\n\n"
        f"MATCHED PAPER (from field: {rec['match_domain']}):\n"
        f"  Title: {rec['match_title']}\n"
        + (f"  Abstract: {rec['abstract']}\n" if rec.get("abstract") else "")
        + f"  Tool's claimed shared structure: {rec['engine_shared_structure'] or '(none)'}\n\n"
        + JUDGE_INSTRUCTIONS
    )
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL, temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": JUDGE_SYSTEM},
                          {"role": "user", "content": user}],
            )
            data = json.loads(resp.choices[0].message.content)
            if data.get("verdict") in VERDICTS and "same_mechanism" in data and "actionable" in data:
                _log_verdict(rec, data)
                return data
        except Exception as e:
            if attempt == 1:
                data = {"verdict": "ERROR", "reason": str(e), "same_mechanism": None,
                        "actionable": None, "surface_vocabulary_only": None,
                        "mechanism_in_question": "", "mechanism_in_paper": ""}
                _log_verdict(rec, data)
                return data
    data = {"verdict": "ERROR", "reason": "invalid JSON after retry", "same_mechanism": None,
            "actionable": None, "surface_vocabulary_only": None,
            "mechanism_in_question": "", "mechanism_in_paper": ""}
    _log_verdict(rec, data)
    return data


def main():
    ap = argparse.ArgumentParser(description="Mechanism-fidelity judge: does engine-STRONG predict a GOOD match?")
    ap.add_argument("--final10", default="final10.json")
    ap.add_argument("--out", default="experiments/judge")
    ap.add_argument("--positives", default="experiments/judge_positives.json",
                    help="known-GOOD analogies; judge must rate >=1 GOOD or it is too harsh to trust")
    args = ap.parse_args()

    if not os.getenv("DEEPSEEK_API_KEY"):
        print("error: DEEPSEEK_API_KEY not set (check .env)"); sys.exit(1)

    recs = build_inputs_from_final10(args.final10)
    results = []
    for r in recs:
        j = judge_one(r)
        results.append({**r, "judge": j})
        cal = " [CALIBRATION]" if r["is_calibration"] else ""
        print(f"  {j.get('verdict','?'):6} {r['name']:22} same_mech={j.get('same_mechanism')} "
              f"actionable={j.get('actionable')} surface={j.get('surface_vocabulary_only')} "
              f"(engine={r['engine_prescreen']}){cal}")

    # ── Step 1: calibration — the judge must rate both known-bad cases not-GOOD ──
    cal = [x for x in results if x["is_calibration"]]
    cal_ok = all(x["judge"].get("verdict") in ("BAD", "WEAK") for x in cal) and len(cal) >= 1
    print("\n=== STEP 1: CALIBRATION (Expert A, Expert B must be not-GOOD) ===")
    for x in cal:
        print(f"  {x['name']}: {x['judge'].get('verdict')} — {x['judge'].get('reason','')[:120]}")
    print(f"  -> negatives {'OK (both not-GOOD)' if cal_ok else 'FAILED'}")

    # ── Step 1b: positive controls — the judge must be able to say GOOD on real analogies ──
    pos_results, pos_ok = [], True
    if args.positives and os.path.exists(args.positives):
        positives = json.load(open(args.positives)).get("positives", [])
        if positives:
            print("\n=== STEP 1b: POSITIVE CONTROLS (judge must rate >=1 GOOD or it's too harsh) ===")
            for r in positives:
                j = judge_one(r)
                pos_results.append({**r, "judge": j})
                print(f"  {j.get('verdict','?'):6} {r['name']} — same_mech={j.get('same_mechanism')} "
                      f"actionable={j.get('actionable')} surface={j.get('surface_vocabulary_only')}")
            pos_ok = any(x["judge"].get("verdict") == "GOOD" for x in pos_results)
            print(f"  -> positives {'OK (>=1 GOOD)' if pos_ok else 'FAILED — judge is a NO-machine; loosen thresholds before trusting 0/10'}")

    judge_valid = cal_ok and pos_ok
    print(f"\n=== JUDGE {'VALID — baseline below is trustworthy' if judge_valid else 'INVALID — fix judge before trusting the baseline'} ===")

    # ── Step 2: does engine-STRONG predict judge-GOOD? ──
    def rate(subset):
        v = [x["judge"].get("verdict") for x in subset]
        good = sum(1 for t in v if t == "GOOD")
        return good, len(v)
    strong = [x for x in results if x["engine_prescreen"] == "STRONG-CANDIDATE"]
    weak = [x for x in results if x["engine_prescreen"] != "STRONG-CANDIDATE"]
    sg, sn = rate(strong); wg, wn = rate(weak); ag, an = rate(results)
    print("\n=== STEP 2: does engine-STRONG predict judge-GOOD? ===")
    print(f"  engine STRONG -> judge GOOD: {sg}/{sn}")
    print(f"  engine WEAK   -> judge GOOD: {wg}/{wn}")
    print(f"  overall GOOD-rate:           {ag}/{an}")
    print("  Interpretation: if STRONG's GOOD-rate is not clearly higher than WEAK's, the engine's "
          "confidence does not predict real match quality.")

    write_md(args.out, results, cal, cal_ok, (sg, sn), (wg, wn), (ag, an))
    with open(f"{args.out}.json", "w") as f:
        json.dump({"judge_valid": judge_valid, "negatives_ok": cal_ok, "positives_ok": pos_ok,
                   "results": results, "positive_controls": pos_results}, f, indent=2)
    print(f"\nwrote {args.out}.json / {args.out}.md")


def write_md(out, results, cal, cal_ok, s, w, a):
    L = ["# Match-fidelity judge — does engine-STRONG mean a GOOD match?", "",
         f"**Calibration (step 1):** {'VALID' if cal_ok else 'INVALID — do not trust the rates below'}.",
         "Expert A + Expert B (known expert-rejected) must be not-GOOD.", ""]
    for x in cal:
        j = x["judge"]
        L.append(f"- {x['name']}: **{j.get('verdict')}** — {j.get('reason','')}")
    L += ["", f"**Step 2 — does engine-STRONG predict judge-GOOD?**", "",
          f"- engine STRONG → judge GOOD: **{s[0]}/{s[1]}**",
          f"- engine WEAK → judge GOOD: **{w[0]}/{w[1]}**",
          f"- overall GOOD-rate: **{a[0]}/{a[1]}**", "",
          "| Candidate | engine | judge | same_mech | actionable | surface-only | reason |",
          "|---|---|---|---|---|---|---|"]
    for x in sorted(results, key=lambda r: r["engine_prescreen"] != "STRONG-CANDIDATE"):
        j = x["judge"]
        L.append(f"| {x['name']} | {x['engine_prescreen']} | **{j.get('verdict')}** | "
                 f"{j.get('same_mechanism')} | {j.get('actionable')} | {j.get('surface_vocabulary_only')} | "
                 f"{(j.get('reason','') or '')[:140]} |")
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
