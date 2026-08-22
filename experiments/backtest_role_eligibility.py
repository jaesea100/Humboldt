"""Offline backtest for PLAN_sentence_role_eligibility_2026-07-03.md §5 Task 1.

Replays the draft role-eligibility prompt (DRAFT_pass1_role_eligibility_prompt_2026-07-03.md)
against (a) the 3 confirmed fabrications, (b) the recoverable hand-labeled sample rows
(18 reflection_used + 15 relational-flag rows), (c) a random slice of CSAbstruct
abstracts with labeled RESULT sentences. One-shot, temperature 0.0, deepseek-chat —
production convention. No production code touched.
"""
import os, json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/Users/jacksoncollins/Desktop/puzzle")
from dotenv import load_dotenv
load_dotenv("/Users/jacksoncollins/Desktop/puzzle/.env")
from openai import OpenAI

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.path.join(REPO, "data", "runs")  # reads backtest_role_eligibility_rows.json, writes results here
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# ---- import pass1 helpers without triggering its supabase client at module scope
# pass1.py creates clients at import; that's fine (env is loaded), but avoid __main__.
from pass1 import clean_json, sanitize_abstract, PROMPT as BASE_PROMPT, coerce_to_str

# ---- build the new prompt: replace the results: block of the current PROMPT
NEW_RESULTS_BLOCK = """results:
Work in two steps, inside this single response.

STEP 1 — locate. Read the abstract as a sequence of sentences, in order. For each sentence, silently consider its role: is it background, an aim or question, a description of method, a statement that an analysis/comparison was performed, or a statement of what was actually found? Identify which sentence(s), if any, state a FINDING — something measured, observed, concluded, or shown to be true. A finding states an OUTCOME, and the outcome may be qualitative: "we show that X is compatible with Y", "X plays a major role, as borne out by our results", "the approach reduces Z" are all FINDINGs even with no number, because they state what was found. The bar is an outcome, not a measurement. A sentence that only asks a question is not a finding (QUESTION_OR_AIM). A sentence that only says an analysis/comparison was performed, or that "results are presented/discussed", WITHOUT stating what the analysis actually showed, is not a finding (PROCEDURAL_NO_OUTCOME). When a sentence both describes an analysis AND states its outcome ("we analyze X and show that Y"), it IS a FINDING — the presence of a stated outcome wins. Sentence position matters: findings usually appear after aims and methods, but rely on the sentence's content, not position alone.

STEP 2 — extract. If a FINDING sentence exists, extract the single most important finding from it as one sentence — it must include what changed or was measured, under what condition, and to what degree or outcome. If multiple findings are reported, extract the one most directly related to structural, mechanical, or system-level behavior. If no sentence in the abstract states a finding, say so via the role and confidence fields — do NOT turn an aim, question, or performed-analysis statement into a finding.

Return results as an object with exactly these four keys:
- "finding": the extracted finding sentence, or "none stated" if no FINDING sentence exists
- "source_span": the abstract sentence(s) the finding was drawn from, copied verbatim or near-verbatim — this text must actually appear in the abstract; if no finding exists, the sentence you would most expect someone to mistake for a finding
- "role": the role of that source sentence — exactly one of: FINDING, QUESTION_OR_AIM, PROCEDURAL_NO_OUTCOME, METHOD_DESCRIPTION, BACKGROUND
- "confidence": HIGH if the source sentence unambiguously states the finding with its outcome; LOW if you are at all unsure the source states this as a settled result. LOW is a legitimate, acceptable answer — an honest LOW is always better than a confident guess.

Examples:

Abstract sentences: "What effects do these metrics exert on user behavior? Do these effects vary among users?"
Wrong: finding = "Metrics exert significant effects on user behavior, varying among users." — the abstract asks these as questions and never answers them.
Right: finding = "none stated", role = "QUESTION_OR_AIM", confidence = "HIGH"

Abstract sentence: "Comparisons are drawn between solution behaviour on growing domains and the behaviour of self-replicating patterns."
Wrong: finding = "Solution behaviour on growing domains differs from self-replicating patterns." — the abstract says a comparison was made, never what it found; the direction "differs from" is invented.
Right: finding = "none stated", role = "PROCEDURAL_NO_OUTCOME", confidence = "HIGH"

Abstract sentence: "The fatigue limit of 316L stainless steel was determined to be 146.45 MPa under constant-amplitude cyclic loading."
Right: finding = that same sentence, source_span = that same sentence, role = "FINDING", confidence = "HIGH"

Abstract sentence: "We analyze the security performance of the proposed schemes, and show that they can be seamlessly interoperative with the existing IEEE 802.15.4 standard."
Right: finding = "The proposed schemes are seamlessly interoperative with the existing IEEE 802.15.4 standard." — the sentence states an outcome ("show that they can be seamlessly interoperative"), so it is a FINDING even though it also names the analysis. role = "FINDING", confidence = "HIGH"

Abstract sentence: "Realizing that tweet content would play a major role in the information propagation dynamics (as borne out by the empirical results reported in this paper), we designed our system accordingly."
Right: finding = "Tweet content plays a major role in information propagation dynamics." — "as borne out by the empirical results reported in this paper" states this as a settled result, so it is a FINDING, not a procedural statement. role = "FINDING", confidence = "HIGH"
"""

start = BASE_PROMPT.index("results:")
end = BASE_PROMPT.index("methods:")
NEW_PROMPT = BASE_PROMPT[:start] + NEW_RESULTS_BLOCK + "\n" + BASE_PROMPT[end:]
NEW_PROMPT = NEW_PROMPT.replace(
    '''{
  "results": "...",
  "methods": "...",
  "key_entities": "...",
  "context": "...",
  "limitations": "..."
}''',
    '''{
  "results": {"finding": "...", "source_span": "...", "role": "...", "confidence": "..."},
  "methods": "...",
  "key_entities": "...",
  "context": "...",
  "limitations": "..."
}''')
assert '"finding"' in NEW_PROMPT and "STEP 1" in NEW_PROMPT

ROLES = {"FINDING", "QUESTION_OR_AIM", "PROCEDURAL_NO_OUTCOME", "METHOD_DESCRIPTION", "BACKGROUND"}

def call_model(abstract):
    raw = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": NEW_PROMPT.replace("{abstract}", sanitize_abstract(abstract))}],
        temperature=0.0,
    ).choices[0].message.content
    return json.loads(clean_json(raw))

def run_case(case):
    for attempt in (1, 2):
        try:
            data = call_model(case["abstract"])
            r = data.get("results", {})
            if isinstance(r, str):
                r = {"finding": r, "source_span": None, "role": None, "confidence": None}
            case["out"] = {
                "finding": coerce_to_str(r.get("finding", "")).strip(),
                "source_span": coerce_to_str(r.get("source_span", "")).strip(),
                "role": (r.get("role") or "").strip().upper(),
                "confidence": (r.get("confidence") or "").strip().upper(),
            }
            return case
        except Exception as e:
            if attempt == 2:
                case["out"] = {"error": str(e)}
                return case
            time.sleep(2)

# ---- assemble cases
cases = []
with open(f"{SCRATCH}/backtest_role_eligibility_rows.json") as f:
    for row in json.load(f):
        cases.append({"set": row["group"], "id": row["paper_id"], "domain": row.get("domain"),
                      "abstract": row["abstract"], "prior_results": row.get("extracted_results")})

random.seed(42)
RESULT_LABEL = 4  # ClassLabel order: background, method, objective, other, result
cs_rows = [json.loads(l) for l in open("/Users/jacksoncollins/Desktop/puzzle/data/csabstruct/test.jsonl")]
cs_with_result = [r for r in cs_rows if RESULT_LABEL in r["labels"]]
for r in random.sample(cs_with_result, 30):
    cases.append({"set": "csabstruct", "id": r["abstract_id"],
                  "abstract": " ".join(r["sentences"]),
                  "result_sentences": [s for s, l in zip(r["sentences"], r["labels"]) if l == RESULT_LABEL]})

print(f"cases: {len(cases)}", flush=True)
with ThreadPoolExecutor(max_workers=4) as ex:
    cases = list(ex.map(run_case, cases))

# ---- scoring
def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower())

for c in cases:
    o = c.get("out", {})
    if "error" in o or not o:
        c["score"] = "ERROR"
        continue
    rejected = o["role"] != "FINDING" or o["confidence"] == "LOW" or o["finding"].lower() in ("", "none stated")
    c["gate_would_reject"] = rejected
    if c["set"] == "fabrication":
        c["score"] = "CAUGHT" if rejected else "MISSED"
    elif c["set"] == "csabstruct":
        span_ok = any(norm(o["source_span"])[:80] in norm(s) or norm(s)[:80] in norm(o["source_span"])
                      for s in c["result_sentences"]) if o["source_span"] else False
        c["span_matches_labeled_result"] = span_ok
        c["score"] = "OK" if (not rejected) else "FALSE_REJECT"
    else:
        c["score"] = "REJECTED" if rejected else "ACCEPTED"
    c.pop("abstract", None)

out_path = f"{SCRATCH}/backtest_role_eligibility_results{os.environ.get('BACKTEST_TAG','')}.json"
with open(out_path, "w") as f:
    json.dump(cases, f, indent=1)

from collections import Counter
for s in ("fabrication", "reflection", "relational", "csabstruct"):
    sub = [c for c in cases if c["set"] == s]
    print(s, Counter(c["score"] for c in sub), flush=True)
cs = [c for c in cases if c["set"] == "csabstruct" and c.get("score") != "ERROR"]
print("csabstruct span-match rate:", sum(bool(c.get("span_matches_labeled_result")) for c in cs), "/", len(cs))
print("wrote", out_path)
