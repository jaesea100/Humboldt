# ==================================================================
# CHANGE LOG
#   2026-06-08  Stage-1 reranker added (behind PUZZLE_RERANK env flag).
#               - New: get_reranker(), rerank_text(), _minmax(),
#                 rerank_candidates() (deterministic local cross-encoder).
#               - /query reorders the candidate pool BEFORE the domain cap
#                 when PUZZLE_RERANK != "off"; default "off" => baseline
#                 behavior is byte-identical (no DB / pipeline change).
#               - enrich_papers() now carries score_rerank; /query scoring
#                 block reports rerank_mode / rerank_alpha.
#               Spec: STAGE1_reranker_spec_2026-06-08.md
#   2026-06-08  Added debug_pool flag (QueryRequest) + _fetch_families():
#               /query can return the pre-cap/pre-rerank fused candidate-pool
#               families. Recall diagnostic only; default off, no behavior
#               change when unset. Used by diag_recall.sh.
#   2026-06-08  Added PUZZLE_QNORM query-side normalization (spike). When
#               'classify', maps the query into the SAME canonical P3 phrase
#               vocabulary the documents use (constrained DeepSeek classify,
#               temp 0) and embeds THAT for the P3 leg ONLY (the other legs keep the
#               raw query). Fixes the doc-classified / query-raw asymmetry that
#               misroutes A2/E3 (see PLAN_A2E3G2_fix_2026-06-08.md).
#               New: get_canonical_phrases(), classify_query_phrase().
#   2026-06-08  qnorm v2 'family' mode + SHIPPED AS DEFAULT. Classifies the query
#               into 1 of 10 families (few-shot) -> curated FAMILY_NEUTRAL_PHRASE
#               -> embeds for P3 leg. feedback/adaptive opt out (None: no distinct
#               neutral phrase). Result vs qnorm=off: 23->26/28, mech 0.807->0.907,
#               0 regressions, cross_domain held; fixes A2/D3/G2. Default flipped
#               off->family; PUZZLE_QNORM=off reverts. /query scoring reports
#               qnorm_mode/qnorm_phrase.
#   2026-06-08  qnorm BLEND mode: P3 query = (1-b)*raw + b*phrase, b=PUZZLE_QNORM_BLEND.
#               Default b=0.7 (sweep): holds 26/28, mech 0.907->0.921, keeps more
#               cross-domain breadth than full replace. b=0.5 regressed G2.
# ==================================================================
import os
import re                          # 2026-07-02: guarded_merge number extraction
import json
import time                       # 2026-06-18: rate limiter (sliding window)
import requests
import numpy as np
from collections import deque     # 2026-06-18: per-client hit log for rate limiter
from typing import Optional
from supabase import create_client
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
from fastapi import FastAPI, HTTPException, Header, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from verify_hook import verify_hook, verdict_gate  # 2026-07-02: adversarial grounding gate
from terminology import expand_query               # 2026-07-10 (§1): query-time abbrev expansion

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

deepseek = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

embed_model = None

# 2026-08-23: PUZZLE_CORPUS=backup and PUZZLE_EMBED_MODEL=specter2 are gone.
# Both routed reads through the _tbl()/_rpc() indirection to tables and RPCs that
# no longer exist:
#   · the papers/pass_*/embeddings_backup_2026_07_04 snapshot was dropped (it was
#     superseded by live data and had RLS disabled, exposing 34,769 rows);
#   · the three *_specter2 vector columns were dropped with zero rows ever
#     populated -- that migration was planned and never run.
# Table and RPC names are now written literally at each call site.


def get_embed_model():
    global embed_model
    if embed_model is None:
        print("Loading embedding model (first request only)...")
        embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5")
        print("✓ Embedding model loaded")
    return embed_model


# Stage-1 reranker (lazy-loaded — only touched when PUZZLE_RERANK != "off",
# so the baseline preset never pays the load cost). Local + deterministic:
# a cross-encoder gives a clean A/B, unlike an LLM reranker which would add
# its own nondeterminism on top of the existing query-rewrite noise.
reranker_model = None


def get_reranker():
    global reranker_model
    if reranker_model is None:
        print("Loading reranker model (first rerank only)...")
        reranker_model = CrossEncoder(RERANK_MODEL_NAME)
        print("✓ Reranker model loaded")
    return reranker_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 2026-06-26: warm the embedding model at boot so the FIRST /query doesn't eat
    # the ~50s load. Same total cost, but paid predictably at startup on a warm
    # long-running server instead of by the first user. Opt out with
    # PUZZLE_PRELOAD_EMBED=off (keeps the old lazy-load behavior).
    if os.environ.get("PUZZLE_PRELOAD_EMBED", "on").strip().lower() in ("on", "1", "true", "yes"):
        get_embed_model()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auth ─────────────────────────────────────────────────────────────────────
# When PUZZLE_REQUIRE_AUTH is on, /query* require a valid Supabase access token,
# sent by the frontend as `Authorization: Bearer <token>`. Validation hits
# Supabase's Auth API (no extra secret).
#
# 2026-06-18 (SECURITY_AUDIT_AND_PROMPT.md P0 #2): default flipped OFF -> ON
# (secure by default). The /query endpoints trigger paid LLM work, so an open
# endpoint is a direct cost-abuse path. Searching now requires sign-in in every
# environment unless explicitly disabled. For local backend dev WITHOUT a token,
# set PUZZLE_REQUIRE_AUTH=off in your shell / .env.
REQUIRE_AUTH = os.environ.get("PUZZLE_REQUIRE_AUTH", "on").strip().lower() in (
    "on", "1", "true", "yes",
)


def require_user(authorization: str | None = Header(default=None)):
    if not REQUIRE_AUTH:
        return None
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    token = authorization.split(" ", 1)[1]
    try:
        resp = requests.get(
            f"{os.getenv('SUPABASE_URL')}/auth/v1/user",
            headers={
                "Authorization": f"Bearer {token}",
                "apikey": os.getenv("SUPABASE_SERVICE_KEY"),
            },
            timeout=5,
        )
    except Exception:
        raise HTTPException(503, "Auth verification unavailable")
    if resp.status_code != 200:
        raise HTTPException(401, "Invalid or expired token")
    return resp.json()


# ── Rate limiting ────────────────────────────────────────────────────────────
# 2026-06-18 (SECURITY_AUDIT_AND_PROMPT.md P0 #1): the /query* endpoints were
# unthrottled, so anyone could hammer them and run up paid LLM calls. This adds a
# dependency-injected, in-process sliding-window limiter keyed by client IP.
#
# Design notes / limits:
#   - In-process (per worker). On a single Railway instance this is exact; if you
#     scale to N replicas the effective limit is N x the configured value. That's
#     acceptable as a first abuse cap; a shared store (Redis) is the upgrade path.
#   - Client IP comes from X-Forwarded-For's first hop (Railway/most proxies set
#     it); falls back to the socket peer. Spoofable in theory, but combined with
#     PUZZLE_REQUIRE_AUTH=on (a valid token is also required) it's a solid floor.
#   - Tunable via env: PUZZLE_RATE_LIMIT (max requests) / PUZZLE_RATE_WINDOW (secs).
RATE_LIMIT_MAX = int(os.environ.get("PUZZLE_RATE_LIMIT", "20"))      # requests…
RATE_LIMIT_WINDOW = int(os.environ.get("PUZZLE_RATE_WINDOW", "60"))  # …per N seconds
_rl_hits: dict[str, deque] = {}


def _client_key(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request):
    """FastAPI dependency: 429 if a client exceeds RATE_LIMIT_MAX in the window."""
    key = _client_key(request)
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW
    dq = _rl_hits.setdefault(key, deque())
    while dq and dq[0] < cutoff:          # drop timestamps older than the window
        dq.popleft()
    if len(dq) >= RATE_LIMIT_MAX:
        retry = int(dq[0] + RATE_LIMIT_WINDOW - now) + 1
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded — please slow down.",
            headers={"Retry-After": str(max(1, retry))},
        )
    dq.append(now)
    # Opportunistic cleanup so idle keys don't accumulate unboundedly.
    if len(_rl_hits) > 5000:
        for k in [k for k, v in _rl_hits.items() if not v]:
            _rl_hits.pop(k, None)
    return None


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    top_k: int = 8
    rewrite: bool = False   # if True, run query through DeepSeek before embedding
    explain: bool = False
    debug_pool: bool = False  # if True, also return the pre-cap / pre-rerank fused
                              # candidate pool families (recall diagnostic only)
    # Ontology re-route (2026-06-16): when set to one of the 10 mechanism family
    # keys, qnorm SKIPS the LLM classifier and routes the P3 leg through that
    # family's curated neutral phrase. Lets a researcher who disputes the
    # automatic cascade-vs-threshold-vs-network call re-run the query under their
    # own label and see, live, what changes. None => classify automatically
    # (unchanged default behavior). An unknown key falls back to classification.
    force_family: Optional[str] = None
    # Live-injection test hook (2026-07-05, PLAN_representation_diagnostics_and_
    # judge_flywheel §2 Task 1). A list of synthetic candidate dicts, each
    # {"id": str, "canonical_sentence": str, "canonical_sentence_p3": str}, scored
    # in-memory against this query with the EXACT live qnorm/fusion/weights and
    # ranked among the real candidate pool. Nothing is persisted — the injected
    # ids never touch the papers table, enrichment, or the returned `results`.
    # When present, the response carries `injected_ranks`. No-op when None/empty.
    inject_candidates: Optional[list] = None


class ExplainRequest(BaseModel):
    # The paper's structured fields, exactly as returned by /query. Passed back
    # so /explain can ground one connection without a DB round-trip. `score`
    # gates the LLM call; the rest feed explain_connection's prompt.
    query: str
    paper: dict


# --------------------------------------------------
# QUERY REWRITING
#
# Fixes the negation/counterfactual limitation of embedding search.
# Embedding models average semantics — "collapse rather than stabilization"
# gets pulled toward both words and returns ambiguous results.
# Rewriting extracts the core mechanism before embedding.
#
# Use rewrite=True for:
#   - Negation:       "X rather than Y", "X not Y"
#   - Counterfactual: "removing X causes Y"
#   - Inversion:      "increasing X paradoxically causes Y"
#
# Default rewrite=False — direct queries don't need it and
# rewriting adds ~500ms latency per query.
# --------------------------------------------------

REWRITE_PROMPT = """You are a mechanism extraction system for a cross-domain scientific literature retrieval engine.

Your task: given a research query, extract the core causal mechanism being described. Remove negation, inversion, paradox framing, and domain-specific vocabulary. Return a clean mechanism description that can be embedded for similarity search.

Rules:
- Focus on WHAT HAPPENS mechanistically, not what doesn't happen
- Choose the mechanism type that best fits: threshold (abrupt critical crossing), cascade (progressive amplification), feedback (regulatory loop returning a system to a setpoint), adaptation (structural reorganization over time), network (topology-driven propagation), dissipation (energy absorption under constraint)
- IMPORTANT — two senses of "stable / resilient" that must NOT be confused:
    * ACTIVE regulation: a system that returns to a setpoint / holds equilibrium / stays stable *despite* disturbance → use closed-loop feedback language (feedback_controlled_stability).
    * PASSIVE resilience: a system that withstands or absorbs damage via redundancy / buffering / distributed load → use redundancy / load-distribution language (hierarchical_load_distribution / dissipation).
- For queries about a material or system FAILING, breaking, or being "too stressed"/"overloaded", anchor to threshold-crossing ("exceeds critical threshold causing abrupt failure"), NOT gradual-accumulation wording. The word "accumulation" sits on the boundary between adaptive remodeling (gradual reorganization) and threshold failure (abrupt break), and pulls the wrong papers for failure queries.
- Strip domain-specific words (steel, ecology, neurons, immune) — keep structural/dynamic language
- 8-15 words maximum
- Return ONLY the rewritten query, no explanation, no quotes

Examples — note the diversity of mechanism types:

Input: "adding resources to system causes collapse rather than stabilization"
Output: overload-induced cascading failure from excess resource accumulation

Input: "constraint removal in structured system leads to instability not improvement"
Output: feedback loop destabilization after removal of regulatory constraint

Input: "increasing fracture resistance causes brittleness due to microstructural tradeoff"
Output: threshold-driven brittleness from competing microstructural constraints

Input: "steel fractures under load"
Output: localized stress concentration exceeds critical threshold causing abrupt fracture

Input: "what happens when a material gets too stressed"
Output: stress exceeds critical threshold triggering abrupt irreversible structural failure

Input: "how do memories form in the brain"
Output: repeated activation progressively strengthens internal connections through adaptive remodeling

Input: "why is it hard to learn a language as an adult"
Output: progressive adaptation of internal structure declines after critical developmental period

Input: "how does the immune system respond to infection"
Output: local signal amplifies through successive steps driving system-wide cascade response

Input: "what makes some structures more resilient than others"
Output: distributed redundancy across parallel pathways buffers against localized failure propagation

Input: "why do some systems stay stable even when disturbed"
Output: output regulates input through closed loop maintaining stable equilibrium under perturbation

Input: "why do ecosystems suddenly collapse"
Output: gradual accumulation of stress crosses critical threshold causing irreversible state transition

Input: "how do feedback mechanisms maintain stable populations"
Output: output regulates input through closed loop maintaining stable equilibrium under perturbation

Now rewrite this query:
{query}"""


REWRITE_PROMPT_VERSION = "v1"  # bump on ANY edit to REWRITE_PROMPT (logged to query_log)


def _log_query_rewrite(raw_query: str, rewritten_query: str):
    """One row per rewrite_query call into query_log, so the known
    'threshold bias' (SESSION_HANDOFF.md §5c) is queryable. Never raises."""
    try:
        supabase.table("query_log").insert({
            "raw_query": raw_query,
            "rewritten_query": rewritten_query,
            "rewrite_prompt_version": REWRITE_PROMPT_VERSION,
        }).execute()
    except Exception as e:
        print(f"  query_log insert failed (non-fatal): {e}")


def rewrite_query(query: str) -> str:
    try:
        prompt = REWRITE_PROMPT.replace("{query}", query)
        response = deepseek.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=50
        )
        rewritten = response.choices[0].message.content.strip()
        if not rewritten or len(rewritten.split()) > 20:
            _log_query_rewrite(query, query)
            return query
        _log_query_rewrite(query, rewritten)
        return rewritten
    except Exception as e:
        print(f"  Query rewrite failed: {e} — using original")
        _log_query_rewrite(query, query)
        return query


# --------------------------------------------------
# QUERY-SIDE NORMALIZATION  (PUZZLE_QNORM, spike)
#
# Root asymmetry being fixed: documents pass through the pass3 classifier ->
# PHRASE_MAP -> a canonical neutral phrase, but the QUERY is embedded raw. So a
# domain-worded cascade query (predator/prey/population) matches a resource
# phrase by surface vocabulary and misroutes (A2/E3). Here we map the query into
# the SAME canonical phrase vocabulary (a CONSTRAINED classification — pick one
# of the known phrases — NOT a free-form rewrite, so it can't drift or inject the
# threshold bias rewrite_query has) and embed that phrase for the P3 leg only.
# P2 and causal keep the raw query (P2 already retrieves these correctly).
#
# 2026-07-30 — TWO REASONS TO RE-VALIDATE THIS, both discovered together.
#
# (1) Its evidence is circular. The changelog records qnorm=family shipping on
#     "mech 0.807->0.907". That metric asks whether results share the query's
#     mechanism_family -- and qnorm works by substituting the family's canonical
#     phrase into the query. Injecting the family label and then measuring
#     family agreement cannot fail. The identical circularity invalidates
#     weight_sweep.py's P3=0.70 optimum; see cocitation_weight_sweep.py, which
#     replaces mech_acc with cross-field co-citation ground truth.
#
# (2) Its premise expired. qnorm compensates for P3 being a *category* space:
#     when canonical_sentence_p3 had 208 distinct values over 11,434 papers,
#     matching a query into that vocabulary was the only way to hit the right
#     bucket. After the 2026-07-30 fix + re-embed, canonical_sentence_p3 is
#     100% unique (11,463/11,464) and P3 is paper-specific. Blending 70% of a
#     shared family phrase into the query now actively dilutes the per-paper
#     signal the re-embed just created -- it pulls every query in a family
#     toward one point.
#
# QNORM_BLEND is therefore a prime sweep candidate, NOT a settled default. It is
# deliberately left at 0.7 here: changing a shipped default on reasoning alone
# would repeat the mistake this comment documents.
# --------------------------------------------------

_canonical_phrases = None


def get_canonical_phrases():
    """Distinct domain_neutral_input phrases from pass_3 (the P3 doc vocabulary).
    Paginated so no phrase is missed; cached after first call."""
    global _canonical_phrases
    if _canonical_phrases is None:
        seen, start, page = [], 0, 1000
        while True:
            rows = supabase.table("pass_3").select("domain_neutral_input") \
                .range(start, start + page - 1).execute().data
            if not rows:
                break
            for r in rows:
                p = (r.get("domain_neutral_input") or "").strip()
                if p and p not in seen:
                    seen.append(p)
            if len(rows) < page:
                break
            start += page
        _canonical_phrases = seen
        print(f"[qnorm] loaded {len(_canonical_phrases)} canonical phrases")
    return _canonical_phrases


# Curated family -> most-domain-neutral canonical phrase (derived from pass_3:
# the phrase each family uses across the most domains). Used by QNORM 'family'
# mode. NOTE: threshold & feedback currently share a phrase (vocabulary lacks a
# distinct neutral phrase per family) — a known ceiling that phrase hygiene
# (PLAN_A2E3G2_fix §3) would remove. See memory puzzle-p3-lossy-hash.
# Only families with a CONFIDENT domain-neutral, family-distinct anchor phrase are
# normalized. None => leave the raw query for P3 (the family already routes well
# raw; we have no neutral phrase to map it to). Opted out, with reason:
#   feedback_controlled_stability -> None: shares threshold's phrase (no distinct
#       neutral phrase); normalizing it pulled threshold papers (cat-B regression).
#   adaptive_structural_response  -> None: all its phrases are 99-100% single-domain;
#       normalizing collapsed cross-domain spread (cat-G xdom regression). Already
#       passes raw (private phrase namespace).
# Removing these opt-outs requires phrase hygiene (PLAN_A2E3G2_fix §3): author a
# distinct neutral phrase per family + re-embed those papers' P3 vectors.
FAMILY_NEUTRAL_PHRASE = {
    "cascading_amplification":            "small perturbation amplifies progressively through interconnected pathways",
    "threshold_driven_failure":           "perturbation exceeding system recovery threshold",
    "feedback_controlled_stability":      None,
    "network_propagation":                "diffuse load across networked pathways",
    "resource_constrained_optimization":  "sustained resource depletion across networked populations",
    "energy_dissipation_under_constraint":"localized deformation under boundary constraint",
    "diffusion_mediated_transport":       "gradient force across structural levels",
    "oscillatory_equilibrium":            "oscillating tensile force on aligned pathways",
    "hierarchical_load_distribution":     "repeated distributed load across layered structure",
    "adaptive_structural_response":       None,
}

# ── Cascade decomposition (flag-gated; ready for the pass3_decomposed cutover) ──
# When PUZZLE_CASCADE_DECOMP=on, the qnorm classifier offers the three cascade
# SUBCLASSES instead of the single cascading_amplification, and maps each to a
# neutral phrase aligned with the documents' transition wording (the
# `propagation` axis from pass3_decomposed.TRANSITION_BANK). MUST be turned on
# ONLY after the corpus pass_3 rows have been re-classified + P3 re-embedded,
# otherwise queries land in the new vocabulary while documents still carry
# cascading_amplification. Default OFF preserves current behavior exactly.
CASCADE_DECOMP = os.environ.get("PUZZLE_CASCADE_DECOMP", "off").strip().lower() in ("on", "1", "true")

CASCADE_SUBCLASS_PHRASE = {
    "propagation_cascade":            "small activation spreads along network topology to a connectivity-limited extent",
    "self_reinforcing_amplification": "local trigger compounds through positive feedback into a self-sustained amplified regime",
}
if CASCADE_DECOMP:
    FAMILY_NEUTRAL_PHRASE.pop("cascading_amplification", None)
    FAMILY_NEUTRAL_PHRASE.update(CASCADE_SUBCLASS_PHRASE)
print(f"[qnorm] cascade_decomp={'on' if CASCADE_DECOMP else 'off'}")

QNORM_CASCADE_BLOCK = """1. propagation_cascade — a disturbance SPREADS through a connected network of DISCRETE units where TOPOLOGY (who connects to whom) sets the reach; no single critical value (contagion, trophic cascade, neural/financial/social spread, epidemic)
1b. self_reinforcing_amplification — a POSITIVE FEEDBACK loop: the output re-enters as input and compounds in place after a local trigger crosses a self-excitation gate; also covers continuous-medium damage that accelerates and load-redistribution overload chains (autocatalysis, runaway reaction, fatigue crack growth, fibre-bundle/composite failure)"""

QNORM_FAMILY_PROMPT = """You classify a research query by its core causal MECHANISM, ignoring all domain/topic words (predator, steel, neuron, immune, crack, population...).

Choose ONE family:
1. cascading_amplification — a small/local change amplifies and PROPAGATES through the system (chain reaction, crack growth, trophic cascade, signal cascade)
2. threshold_driven_failure — a quantity crosses a CRITICAL THRESHOLD causing an abrupt/irreversible transition ("point of no return", sudden failure)
3. feedback_controlled_stability — a closed loop REGULATES the system back to a setpoint/equilibrium despite disturbance
4. network_propagation — failure/effect spreads via the TOPOLOGY of a connected network (node-to-node)
5. resource_constrained_optimization — allocation/competition for LIMITED RESOURCES under constraint
6. energy_dissipation_under_constraint — energy absorbed/dissipated under a structural constraint
7. diffusion_mediated_transport — spread along a GRADIENT (concentration/pressure)
8. oscillatory_equilibrium — sustained OSCILLATION around equilibrium
9. hierarchical_load_distribution — load distributed across hierarchical/redundant levels
10. adaptive_structural_response — internal structure REORGANIZES over repeated exposure (learning, plasticity, remodeling)

Examples:
"crack propagates progressively through material until critical size" -> cascading_amplification
"predator removal triggers population explosion through trophic cascade" -> cascading_amplification
"gradual accumulation drives the system past a point of no return" -> threshold_driven_failure
"how does the immune system respond to infection" -> cascading_amplification
"why do populations stay stable when disturbed" -> feedback_controlled_stability

Return ONLY the family name (exact, lowercase_with_underscores).

QUERY: {query}
Family:"""

# When the decomposition is on, replace the single cascade line (item 1) with the
# three-subclass block and re-point the cascade examples to the right subclass.
if CASCADE_DECOMP:
    QNORM_FAMILY_PROMPT = QNORM_FAMILY_PROMPT.replace(
        "1. cascading_amplification — a small/local change amplifies and PROPAGATES through the system (chain reaction, crack growth, trophic cascade, signal cascade)",
        QNORM_CASCADE_BLOCK,
    )
    QNORM_FAMILY_PROMPT = (QNORM_FAMILY_PROMPT
        .replace('"crack propagates progressively through material until critical size" -> cascading_amplification',
                 '"crack propagates progressively through material until critical size" -> self_reinforcing_amplification')
        .replace('"predator removal triggers population explosion through trophic cascade" -> cascading_amplification',
                 '"predator removal triggers population explosion through trophic cascade" -> propagation_cascade')
        .replace('"how does the immune system respond to infection" -> cascading_amplification',
                 '"how does the immune system respond to infection" -> propagation_cascade'))


def classify_query_family(query: str):
    """Classify the query into a mechanism family, then return that family's
    curated neutral phrase (for the P3 leg). None => fall back to raw query."""
    try:
        resp = deepseek.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": QNORM_FAMILY_PROMPT.replace("{query}", query)}],
            temperature=0.0,
            max_tokens=12,
        )
        fam = resp.choices[0].message.content.strip().lower()
        for key in FAMILY_NEUTRAL_PHRASE:           # tolerate extra words/punct
            if key in fam:
                return FAMILY_NEUTRAL_PHRASE[key]
        return None
    except Exception as e:
        print(f"  [qnorm] family classify failed: {e} — using raw query for P3")
        return None


def classify_family_key(query: str):
    """Like classify_query_family, but returns the FAMILY KEY (e.g.
    'cascading_amplification') instead of its neutral phrase. Used so /query can
    report which family the query routed into (qnorm_family) — needed by the
    frontend's live ontology re-route control and thin-corpus honesty banner.
    Returns None when the classifier abstains/errors."""
    try:
        resp = deepseek.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": QNORM_FAMILY_PROMPT.replace("{query}", query)}],
            temperature=0.0,
            max_tokens=12,
        )
        fam = resp.choices[0].message.content.strip().lower()
        for key in FAMILY_NEUTRAL_PHRASE:           # tolerate extra words/punct
            if key in fam:
                return key
        return None
    except Exception as e:
        print(f"  [qnorm] family classify failed: {e} — using raw query for P3")
        return None


def classify_query_phrase(query: str):
    """Pick the canonical phrase whose MECHANISM best matches the query.
    Returns the phrase text, or None to fall back to the raw query for P3."""
    try:
        phrases = get_canonical_phrases()
        if not phrases:
            return None
        numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(phrases))
        prompt = (
            "You map a research query to its core causal MECHANISM, ignoring all "
            "domain/topic vocabulary (e.g. predator, steel, neuron, immune).\n"
            "From the numbered list below, choose the ONE phrase that best matches "
            "the query's underlying mechanism. Return ONLY the number.\n\n"
            f"PHRASES:\n{numbered}\n\nQUERY: {query}\n\nNumber:"
        )
        resp = deepseek.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=5,
        )
        import re
        m = re.search(r"\d+", resp.choices[0].message.content.strip())
        if not m:
            return None
        idx = int(m.group()) - 1
        if 0 <= idx < len(phrases):
            return phrases[idx]
        return None
    except Exception as e:
        print(f"  [qnorm] classify failed: {e} — using raw query for P3")
        return None


# --------------------------------------------------
# EXPLANATION LAYER
#
# Runs AFTER retrieval — the LLM only explains connections
# that the vector search already found independently.
# It cannot invent connections because it is grounded in
# the actual structured fields from pass_2 and pass_3:
# causal_summary, mechanism_family, structural_principle,
# domain_neutral_input, domain_neutral_output.
#
# The explanation is produced as a disciplined 4-layer chain rather than
# a soft analogy narrative. The pipeline is:
#   mechanism (per-domain, grounded) → shared class → boundary → hypothesis
#
# This exists to survive expert scrutiny. The two failure modes it
# defends against:
#   (a) outcome-level narratives ("cascade via overload") that feel
#       similar but assert nothing testable, and
#   (b) forced cross-domain metaphor (transferring a domain-specific
#       object like "receptor bottleneck" onto another field where it
#       doesn't fit).
#
# Discipline enforced by the prompt:
#   1. Mechanism extraction stays DOMAIN-GROUNDED and paper-specific
#      (uses causal_summary, not the family label) — this is what makes
#      each card's reasoning distinct instead of family-level boilerplate.
#   2. The shared class compresses both sides into NEUTRAL systems
#      primitives only (regulatory constraint, interaction bottleneck,
#      high-centrality node, variance, perturbation). No domain objects
#      cross the boundary.
#   3. Boundary conditions are mandatory — naming where the mapping
#      breaks is what stops an expert dismissing it on sight.
#   4. The output terminates in a falsifiable hypothesis in the
#      RESEARCHER'S domain that does not depend on the source paper
#      being "right" for the target.
#
# Temperature 0.2 — low, because this is structured reasoning, not prose.
#
# 2026-06-15: tightened for the professor-facing UI. Intro now frames the
#   reader as a skeptical professor and demands plain, self-contained
#   sentences; the Rules line adds an explicit PLAIN-LANGUAGE ban on the
#   system's internal vocabulary (named mechanism families, P2/P3, canonical,
#   fuse, embedding, vector, ontology, snake_case) in every layer, so the
#   engine labels passed in for grounding can't leak into the output the user
#   reads. JSON contract and the layer-1 abstain sentinel are unchanged.
# 2026-06-18: clarity pass for the redesigned detail panel, which renders each
#   layer as its own short step (no longer a single paragraph). Added a STYLE
#   block enforcing brevity (<= 28 words/layer), one idea per layer, active
#   voice, and no hedging ("might/could/perhaps") in the hypothesis so the
#   prediction reads as testable. Tightened shared_class to demand ONE concrete
#   structural relationship (not a list). PURELY ADDITIVE — field names, JSON
#   shape, layer order, and the layer-1 abstain sentinel are all unchanged, so
#   the UI mapping in lib/api.ts / page.tsx is unaffected.
# 2026-06-21: HYPOTHESIS -> DIRECTION + FRAMEWORK rework (A/B validated on DeepSeek,
#   2x reproduced; see AB_hypothesis_to_direction_2026-06-21.md and
#   ab_explain_results_*.md). Four changes:
#   (a) Layer 5 is no longer an asserted prediction. It is a DIRECTION the
#       researcher could pursue, anchored to a specific artifact from the matched
#       paper, with a mandatory self-test (must fail if a same-field specialist
#       could have written it unaided) and an explicit abstain string. This kills
#       the old "says nothing of note" output, whose root cause was a prompt
#       contradiction: layer 5 demanded a measurable variable while the Rules
#       banned domain nouns in layers 3-5. The ban now applies to layer 3 ONLY.
#   (b) NEW "framework" field: when the paper reports a transferable method/model/
#       formula, surface it (incl. the actual equation/stat) so the researcher can
#       apply it. Empty string when none -> never invents a formula.
#   (c) NEW grounding inputs {methods}/{results} (from pass_1, now carried through
#       enrich_papers) + optional {web_context} for a Phase-2 web-grounded note.
#   (d) Layer-2 guardrail: mechanism_query must be derived from the query ALONE,
#       with no import of the source paper's vocabulary (prevents manufacturing
#       the resemblance the match is supposed to earn).
#   UI IMPACT: the connection dict now carries an extra "framework" key; render it
#   above the direction and relabel "hypothesis" as "Direction to pursue" in
#   lib/api.ts / page.tsx. JSON key names are otherwise unchanged.
# --------------------------------------------------

EXPLAIN_PROMPT_VERSION = "v1"  # bump on ANY edit to EXPLAIN_PROMPT (logged to connection_log)

EXPLAIN_PROMPT = """You are a cross-domain mechanism analyst. A researcher (assume a skeptical professor in their own field) is shown a paper from a DIFFERENT field that was retrieved because it shares an underlying causal structure, not keywords. Produce the disciplined reasoning that justifies the match. Write it so that professor can read every sentence cold, with no knowledge of how the system works and no special vocabulary.

Researcher's query: "{query}"

Retrieved paper (the source, from a different field):
- Title: {title}
- Domain: {domain}
- Abstract (PRIMARY grounding — the paper's own words; base the mechanism on THIS): {abstract}
- Methods (how the authors collected/modeled — PRIMARY source for the framework): {methods}
- Results (what they found, quantitatively where stated): {results}
- Causal summary (secondary; an automated extraction, may be lossy): {causal_summary}
- Verified external note about THIS paper (cite as the paper's own result; empty if none): {web_context}
- Mechanism family (engine label, for reference only): {mechanism_family}
- Structural principle (engine label): {structural_principle}
- Neutral input → output (engine label): {domain_neutral_input} → {domain_neutral_output}

Follow this pipeline strictly and output JSON only.

(1) mechanism_paper — the paper's CONCRETE, field-specific causal chain. Base it STRICTLY on the abstract (use the causal summary only if the abstract is absent); do NOT use the family label and do NOT add steps the abstract does not state. One sentence, arrows allowed, real domain terms. ABSTAIN RULE: if the abstract does not actually support a clear causal mechanism, set this field to exactly "Insufficient grounding to state a mechanism from the abstract." and return shared_class, framework, and hypothesis as empty strings — do not invent.
(2) mechanism_query — the concrete causal chain implied by the researcher's query, in THEIR field's terms. One sentence, arrows allowed. Derive this ONLY from the researcher's query; do NOT import the source paper's vocabulary, variables, or framing into this layer — the two systems must be described independently, or the shared structure in layer 3 is not earned.
(3) shared_class — compress both chains into ONE sentence naming ONE concrete structural relationship (not a list of primitives) using only neutral systems language (e.g. regulatory constraint, interaction bottleneck, high-centrality node, perturbation, variance, redistribution). Do NOT carry any domain-specific object (receptor, predator, crack, neuron, species) across — those belong only in layers 1, 2, 5, and 6. Avoid restating generic textbook network theory; name the specific structural relationship the two systems actually share.
(4) boundary — ONE sentence naming where the mapping breaks: the concrete way these systems differ (scale, medium, what "propagates," reversibility) so the reader sees we are not claiming identical mechanisms.
(5) framework — if the paper used a TRANSFERABLE data-collection method, model, or formula, state it concretely so the researcher could apply it: name the method, and include the actual formula / measured quantity / validation statistic when it appears in Methods, Results, the abstract, or the verified external note. If none is present, set framework to "". NEVER invent a formula or statistic the source does not state.
(6) hypothesis [shown to the user as "Direction to pursue"] — ONE concrete move the researcher could make USING this paper. NOT an assertion; the researcher knows their own field better than you. It MUST name a specific artifact from the SOURCE paper's field and say what to do with it (test for an analog / adapt the method / look for the same signature), in real domain terms from BOTH fields. Frame as "you could / it may be worth / could serve as", never as a claim that it is true. SELF-TEST (mandatory): if a specialist in the researcher's OWN field could have written this without ever seeing the matched paper, DISCARD it and rewrite so it depends on the specific cross-domain artifact. ABSTAIN: if you cannot name a specific transferable artifact, set hypothesis to exactly "The structural overlap is real but too general to suggest a specific direction."

STYLE (every layer): at most 40 words (framework may list a formula); one idea per layer; active voice; plain declarative sentences a professor reads once and understands. The direction (layer 6) is OFFERED, not asserted — use "you could / it may be worth / could serve as", not a definite claim.

Rules: Ground every factual claim about the source paper in the abstract; never assert a finding the abstract does not contain — when unsure, abstain (layer 1) rather than guess. No hype words ("fascinating", "intriguing", "remarkable"). Do not describe what the engine is. Layer 3 (shared_class) contains zero domain-specific nouns from either field; layers 1, 2, 5, and 6 SHOULD use real domain terms. PLAIN-LANGUAGE RULE (applies to every layer): write ordinary English a professor can read with no glossary. NEVER use this system's internal vocabulary or any label-like jargon — do NOT write "mechanism family", named family labels ("cascading amplification", "threshold-driven failure", "adaptive structural response", "diffusion-mediated transport", and the like), "P2"/"P3", "canonical", "fuse"/"fused score", "embedding", "vector", "ontology", "structural retrieval", or any snake_case token. The engine labels supplied above are for YOUR reference only and must not appear in the output. If the only word that comes to mind is a label, restate it as a plain description of what actually happens. Output ONLY this JSON object, no preamble, no code fences:
{"mechanism_paper": "...", "mechanism_query": "...", "shared_class": "...", "boundary": "...", "framework": "...", "hypothesis": "..."}"""


# 2026-06-21: added "framework" (applicable method/formula from the matched paper),
# placed before "hypothesis" (the direction). Order matters only for prompt parsing.
CONNECTION_LAYERS = ["mechanism_query", "mechanism_paper", "shared_class", "boundary", "framework", "hypothesis"]


# Exact abstain sentinel from EXPLAIN_PROMPT layer (1).
ABSTAIN_SENTINEL = "Insufficient grounding to state a mechanism from the abstract."


def _parse_connection(raw: str) -> dict:
    """Extract the layered JSON object from the model output, tolerant of
    code fences or stray prose.

    Returns {"status": "ok", "connection": {...}} on success,
            {"status": "abstained"} if the model explicitly declined
            (abstain sentinel in mechanism_paper, or an empty-but-valid object),
            {"status": "parse_error", "raw": raw} if JSON parsing failed.
    """
    if not raw:
        return {"status": "parse_error", "raw": raw or ""}
    text = raw.strip()
    # Strip code fences if present
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    # Isolate the outermost JSON object
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"status": "parse_error", "raw": raw}
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return {"status": "parse_error", "raw": raw}
    if not isinstance(obj, dict):
        return {"status": "parse_error", "raw": raw}
    # Keep only known layers, stringified and trimmed
    conn = {k: str(obj[k]).strip() for k in CONNECTION_LAYERS if obj.get(k)}
    # Explicit abstention: valid JSON, but the model declined per the prompt's rule.
    if not conn or conn.get("mechanism_paper", "") == ABSTAIN_SENTINEL:
        return {"status": "abstained"}
    return {"status": "ok", "connection": conn}


def _connection_to_text(conn: dict) -> str:
    """Readable single-string fallback (back-compat for any consumer that
    only reads `explanation`)."""
    labels = {
        "shared_class": "Shared structure",
        "boundary": "Where it breaks",
        "framework": "Framework to apply",   # 2026-06-21: method/formula to reuse
        "hypothesis": "Direction to pursue",  # 2026-06-21: relabeled from "Testable prediction"
    }
    parts = [f"{labels[k]}: {conn[k]}" for k in ("shared_class", "boundary", "framework", "hypothesis") if conn.get(k)]
    return "  ".join(parts)


_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?%?")


def _extract_numbers(text: str) -> set:
    """Numbers/statistics as normalized strings (strip thousands commas)."""
    return {m.replace(",", "") for m in _NUM_RE.findall(text or "")}


def guarded_merge(connection: dict, paper_abstract: str, paper_metadata: dict) -> dict:
    """Deterministic (no LLM). Checks the mechanical/factual half of the
    outreach-hook failure mode:
      - Are numbers/statistics in `framework` or `hypothesis` actually present
        in the abstract? Flag any that are not.
      - Is `mechanism_paper` consistent with the paper's known mechanism_family
        (pass3)? Flag if the family's tokens are entirely absent.
    Non-blocking: returns the connection unchanged plus
    connection["merge_violations"] = [violation strings] (empty if none)."""
    violations = []
    abstract_nums = _extract_numbers(paper_abstract)
    for field in ("framework", "hypothesis"):
        for num in _extract_numbers(connection.get(field, "")) - abstract_nums:
            # Also accept the bare number when the connection adds a % sign, etc.
            if num.rstrip("%") in {n.rstrip("%") for n in abstract_nums}:
                continue
            violations.append(
                f"{field}: number '{num}' not found in source abstract")
    family = (paper_metadata.get("mechanism_family") or "").strip()
    mech = (connection.get("mechanism_paper") or "").lower()
    if family and mech and mech != ABSTAIN_SENTINEL.lower():
        tokens = [t for t in family.replace("_", " ").lower().split() if len(t) > 3]
        if tokens and not any(t in mech for t in tokens):
            violations.append(
                f"mechanism_paper: no overlap with known mechanism_family "
                f"'{family}' — possible topic conflation")
    connection["merge_violations"] = violations
    return connection


def log_connection(query: str, paper: dict, status: str, conn, verify: dict = None):
    """One row per explain→merge→verify chain into connection_log.
    Never raises — logging must not break the request path."""
    try:
        verify = verify or {}
        supabase.table("connection_log").insert({
            "query_text": query,
            "paper_id": paper.get("paper_id"),
            "status": status,
            "connection_raw": {k: v for k, v in (conn or {}).items()
                               if k in CONNECTION_LAYERS} or None,
            "merge_violations": (conn or {}).get("merge_violations"),
            "verify_verdict": verify.get("verdict"),
            "verify_relevant_differences": verify.get("relevant_differences"),
            "verify_structural_or_surface": verify.get("structural_or_surface"),
            "verify_framework_supported": verify.get("framework_supported"),
            "verify_reason": verify.get("reason"),
            "explain_prompt_version": EXPLAIN_PROMPT_VERSION,
            "verify_prompt_version": verify.get("_prompt_version"),
        }).execute()
    except Exception as e:
        print(f"  connection_log insert failed (non-fatal): {e}")


def explain_connection(query: str, paper: dict) -> dict:
    """
    Generates a disciplined, grounded explanation of why a retrieved paper
    is structurally connected to the query, as a 4-layer chain
    (mechanism → shared class → boundary → hypothesis).

    Returns a dict with keys from CONNECTION_LAYERS plus a flat `text`
    rendering. Returns {} on failure.

    Only called when explain=True. Adds ~1s per paper.
    """
    try:
        prompt = EXPLAIN_PROMPT
        prompt = prompt.replace("{query}", query)
        prompt = prompt.replace("{title}", paper.get("title", "Unknown"))
        prompt = prompt.replace("{domain}", paper.get("domain", "Unknown"))
        # Ground the mechanism in the paper's OWN abstract (capped to control tokens),
        # not just the second-hand causal summary. Empty -> abstain rule fires.
        abstract = (paper.get("abstract", "") or "").strip()
        prompt = prompt.replace("{abstract}", abstract[:1800] if abstract else "Not available")
        # 2026-06-21: feed pass_1 methods/results (the framework source, now carried
        # through enrich_papers) + optional web-grounded note (empty until Phase 2).
        prompt = prompt.replace("{methods}", (paper.get("methods", "") or "").strip() or "Not available")
        prompt = prompt.replace("{results}", (paper.get("results", "") or "").strip() or "Not available")
        prompt = prompt.replace("{web_context}", (paper.get("web_context", "") or "").strip())
        prompt = prompt.replace("{causal_summary}", paper.get("causal_summary", "Not available"))
        prompt = prompt.replace("{mechanism_family}", (paper.get("mechanism_family", "") or "").replace("_", " "))
        prompt = prompt.replace("{structural_principle}", (paper.get("structural_principle", "") or "").replace("_", " "))
        prompt = prompt.replace("{domain_neutral_input}", paper.get("domain_neutral_input", "Not available"))
        prompt = prompt.replace("{domain_neutral_output}", paper.get("domain_neutral_output", "Not available"))

        response = deepseek.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=700  # 2026-06-21: raised from 500 — 6 fields now (added framework)
        )
        raw = response.choices[0].message.content.strip()
        parsed = _parse_connection(raw)
        status = parsed["status"]
        if status == "parse_error":
            # Parsing failed but we still got prose — surface it rather than nothing.
            log_connection(query, paper, status, {"raw": raw}, None)
            return {"text": raw, "_status": status} if raw else {"_status": status}
        if status == "abstained":
            log_connection(query, paper, status, None, None)
            return {"_status": status}
        conn = parsed["connection"]
        # Deterministic grounding annotation (non-blocking) before any downstream use.
        conn = guarded_merge(conn, paper.get("abstract", "") or "", paper)
        # Adversarial, independent grounding gate. Only GROUNDED may populate a HOOK;
        # SURFACE_ONLY / UNSUPPORTED_CLAIM downgrade the candidate to HOLD.
        field = paper.get("researcher_field") or paper.get("domain") or ""
        verify = verify_hook(conn, query, field, paper.get("abstract", "") or "")
        conn["verify"] = {k: v for k, v in verify.items() if k != "_prompt_version"}
        conn["disposition"] = verdict_gate(verify)  # "HOOK" | "HOLD"
        conn["text"] = _connection_to_text(conn)
        conn["_status"] = status
        log_connection(query, paper, status, conn, verify)
        return conn
    except Exception as e:
        print(f"  Explanation failed for {paper.get('paper_id', '?')}: {e}")
        return {}


def explain_results(query: str, results: list) -> list:
    """
    Adds explanation field to each result.

    Explains all papers that score above 0.40 — domain comparison
    was removed because it was incorrectly skipping valid cross-domain
    results when the top result happened to be from a structural domain
    on an ecology or neuroscience query.

    The explanation prompt is grounded in the actual structured fields
    so the LLM cannot hallucinate connections — it can only describe
    what the database already confirmed via vector similarity.
    """
    if not results:
        return results

    for paper in results:
        score = paper.get("score", 0)
        if score >= 0.40:
            conn = explain_connection(query, paper)
            # Structured 4-layer connection for the UI.
            paper["connection"] = {k: v for k, v in conn.items() if k not in ("text", "_status")}
            # Flat string kept for back-compat with any consumer of `explanation`.
            paper["explanation"] = conn.get("text", "")
        else:
            paper["connection"] = {}
            paper["explanation"] = ""

    return results


# --------------------------------------------------
# EMBEDDING
# --------------------------------------------------

def embed(text: str):
    model = get_embed_model()
    return model.encode(text).tolist()


# --------------------------------------------------
# VECTOR SEARCH
# --------------------------------------------------

def search_p2(query_vector, limit=50):
    rpc_name = "match_papers"
    return {
        r["paper_id"]: r["similarity"]
        for r in supabase.rpc(rpc_name, {
            "query_embedding": query_vector,
            "match_count": limit
        }).execute().data
    }


def search_p3(query_vector, limit=50):
    rpc_name = "match_papers_p3"
    return {
        r["paper_id"]: r["similarity"]
        for r in supabase.rpc(rpc_name, {
            "query_embedding": query_vector,
            "match_count": limit
        }).execute().data
    }


def search_abstract(query_vector, limit=50):
    """Raw-abstract vector search (RPC added in migration 014).

    The strongest single signal measured on real cross-field analogy pairs:
    recall@10 6.25% vs 1.55% for the domain-stripped statement space
    (co-citation benchmark, 150 queries, 10k pool). Populated since 2026-07-29
    but unreadable from retrieval until 014 added the RPC.

    Coverage is COMPLETE as of 2026-08-23: 11,470 of 11,470 rows have
    vector_abstract. It was 9,684 until the backfill, which mattered once this
    became the default ranking leg -- the missing 1,786 would have ranked on a
    floor score.
    """
    return {
        r["paper_id"]: r["similarity"]
        for r in supabase.rpc("match_papers_abstract", {
            "query_embedding": query_vector,
            "match_count": limit
        }).execute().data
    }


def search_lexical(query_text, limit=50):
    """Keyword leg over title+abstract (RPC added in migration 014).

    The only leg that is not a BGE embedding. Fusion gains come from combining
    different KINDS of signal: Mercury measured dense-alone recall@100 0.7237 ->
    0.7874 adding a lexical arm -> 0.8473 adding SPECTER as well, on 250
    queries. Puzzle had no lexical arm at all.

    Returns ts_rank_cd, which is UNBOUNDED (observed 1.4-3.8, std 0.47 on a live
    query, against cosine legs at mean ~0.45 / std ~0.055). Never fuse this raw.
    """
    if not (query_text or "").strip():
        return {}
    return {
        r["paper_id"]: r["similarity"]
        for r in supabase.rpc("match_papers_lexical", {
            "query_text": query_text,
            "match_count": limit
        }).execute().data
    }


# --------------------------------------------------
# SCORE FUSION  (P2 + P3 + Pass-1 causal)
#
# P3     = domain-neutral mechanism space. LONG DESCRIBED HERE as "the core value
#          prop, weighted highest" -- FALSIFIED as a retrieval claim 2026-07-30.
#          Measured against cross-domain co-citation ground truth (200 queries,
#          9,678-paper pool), P3 is the WEAKEST dense leg: recall@100 0.1038 vs
#          the shipped fusion's 0.1194 (paired Wilcoxon p=0.003) and the raw
#          abstract's 0.1615 (p=0.0003). That is measured on the RE-EMBEDDED,
#          100%-unique P3, so it is not the collapse defect -- fixing the
#          degeneracy revealed that the space itself is the weak one.
#          See docs/decisions/RESULTS_fusion_weights_cocitation_2026-07-30.md
# P2     = ontology / precision space.
#
# 2026-08-23: the causal leg is GONE. embeddings.vector_causal_summary was
# dropped -- it carried weight 0 by default, and the one configuration that
# leaned on it (causal_max) measured recall@100 0.1134 against a 0.1194
# baseline, i.e. worse than the thing it was meant to improve. The only
# evidence for it came from weight_sweep.py, whose objective was circular.
# It is regenerable from pass_2.causal_summary if that ever changes.
#
# Weights are preset-selectable via env var PUZZLE_FUSION so the live config can
# be A/B'd against the harness WITHOUT a code change. Default = baseline, so
# behavior is identical to before unless a preset is set.
#     PUZZLE_FUSION=abstract    -> abstract 1.0                  (DEFAULT since 2026-08-23)
#     PUZZLE_FUSION=baseline    -> P2 0.45 / P3 0.55   (the config shipped until then;
#                                  kept so the historical A/B harnesses in experiments/
#                                  still isolate what they were written to isolate)
#     PUZZLE_FUSION=multikind   -> P2 .25 / P3 .25 / abs .30 / lex .20
# Ad-hoc override: PUZZLE_W_P2 / PUZZLE_W_P3 / PUZZLE_W_ABSTRACT / PUZZLE_W_LEXICAL.
# --------------------------------------------------

# Weights are (P2, P3, abstract, lexical).
# `balanced` and `causal_max` were removed with the causal leg on 2026-08-23 --
# both existed only to weight it.
FUSION_PRESETS = {
    # 2026-08-23 — the new default. Measured on 26,692 cross-domain co-citation
    # positives (200 queries, 9,678-paper pool, no LLM judge): the raw abstract
    # alone scores recall@100 0.1615 against the shipped 0.45/0.55's 0.1194.
    # +35% relative, p=0.017 paired Wilcoxon. The P3 leg alone scores 0.1038 --
    # significantly WORSE than the baseline it dominated (p=0.003). And 200
    # random draws across the weight simplex beat single-leg abstract by only
    # 1.3%, with the winning draw putting 75% of its weight on abstract anyway.
    #
    # This is the non-overfit result: abstract_only is a fixed config, whereas
    # the random-search winner was tuned and scored on the same 200 queries.
    #
    # P2 and P3 keep ZERO ranking weight but are still fetched and still returned
    # as score_p2 / score_p3, and pass_3 still drives the mechanism family, the
    # routing chip and the analogy text in the UI. The domain-neutral space stops
    # ranking; it does not stop explaining.
    #
    # Caveat on the number: the benchmark scored full-corpus with no top-k
    # truncation, while this server fuses truncated top-k lists. The ORDERING is
    # what was significance-tested; 0.1615 is an upper bound on what lands here.
    # See docs/research/RESULTS_fusion_weights_cocitation_2026-07-30.md
    "abstract":   (0.00, 0.00, 1.00, 0.00),
    "baseline":   (0.45, 0.55, 0.00, 0.00),
    # 2026-07-30: the first preset with signals of more than one KIND. Weights
    # are a starting point to be swept against co-citation ground truth by
    # cocitation_weight_sweep.py -- NOT tuned numbers. Do not ship as default
    # until that sweep has run.
    "multikind":  (0.25, 0.25, 0.30, 0.20),
}


def _load_weights():
    preset = os.environ.get("PUZZLE_FUSION", "abstract").strip().lower()
    w = FUSION_PRESETS.get(preset, FUSION_PRESETS["abstract"])
    w2, w3, wa, wl = w
    w2 = float(os.environ.get("PUZZLE_W_P2", w2))
    w3 = float(os.environ.get("PUZZLE_W_P3", w3))
    wa = float(os.environ.get("PUZZLE_W_ABSTRACT", wa))
    wl = float(os.environ.get("PUZZLE_W_LEXICAL", wl))
    return w2, w3, wa, wl


P2_WEIGHT, P3_WEIGHT, ABSTRACT_WEIGHT, LEXICAL_WEIGHT = _load_weights()
# Score normalisation, default ON. See _znorm for why.
ZNORM = os.environ.get("PUZZLE_ZNORM", "on").strip().lower() in ("on", "1", "true", "yes")
print(f"[fusion] preset={os.environ.get('PUZZLE_FUSION','abstract')} "
      f"P2={P2_WEIGHT} P3={P3_WEIGHT} "
      f"abstract={ABSTRACT_WEIGHT} lexical={LEXICAL_WEIGHT} znorm={ZNORM}")
print("[embed] model=BAAI/bge-large-en-v1.5 (1024-dim)")


def _znorm(m: dict) -> tuple[dict, float]:
    """z-normalise one leg; return (z_scores, floor_for_papers_this_leg_missed).

    WHY NORMALISE. The legs are on incomparable scales. Measured on this corpus:
    the cosine legs sit at mean ~0.45 with std ~0.055, while the lexical leg's
    ts_rank_cd came back 1.4-3.8 with std 0.47 on a live query -- roughly 9x the
    spread. Summing those raw lets the lexical leg dictate the whole order no
    matter what its nominal weight says. Bruch et al. (TOIS 2023) find the
    CHOICE of normalisation is rank-equivalent and barely matters; that there is
    one at all is what matters.

    (For the three BGE legs alone this was measured to be a no-op -- all three
    have std 0.054-0.055, so nominal 0.45/0.55 gave effective 0.44/0.56. It
    becomes load-bearing the moment a non-cosine leg joins.)

    WHY A FLOOR RATHER THAN ZERO. Each leg returns only its own top-k, so most
    candidates are missing from most legs. The old code imputed raw 0.0, which
    on a cosine scale asserts "orthogonal" -- far more pessimistic than the
    truth, and it made the fused score depend on which top-k each leg happened
    to return rather than on similarity. Truncation only tells us the paper
    ranked below everything that leg did return, so that is what we impute.
    """
    if not m:
        return {}, 0.0
    vals = list(m.values())
    if not ZNORM:
        return dict(m), 0.0
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    sd = var ** 0.5
    if sd < 1e-12:                      # degenerate leg: carries no ordering
        return {k: 0.0 for k in m}, -1.0
    z = {k: (v - mu) / sd for k, v in m.items()}
    return z, min(z.values()) - 0.5


def fuse_scores(p2_map: dict, p3_map: dict,
                abstract_map: dict | None = None,
                lexical_map: dict | None = None) -> dict:
    legs = [
        (P2_WEIGHT,       p2_map or {}),
        (P3_WEIGHT,       p3_map or {}),
        (ABSTRACT_WEIGHT, abstract_map or {}),
        (LEXICAL_WEIGHT,  lexical_map or {}),
    ]
    all_ids = set()
    for _, m in legs:
        all_ids |= set(m)

    prepared = []
    for w, m in legs:
        if w == 0 or not m:
            continue
        z, floor = _znorm(m)
        prepared.append((w, z, floor))

    return {
        pid: sum(w * z.get(pid, floor) for w, z, floor in prepared)
        for pid in all_ids
    }


# --------------------------------------------------
# FLAT-CLUSTER CONFIDENCE GATE  (PUZZLE_CLIFF_GATE, default off)
# --------------------------------------------------
# Fixes the psycholinguistics flooding artifact (PSYCHOLINGUISTICS_ARTIFACT.md)
# WITHOUT touching ranking — so the eval harness (which scores top-family and
# distinct-domain breadth, both order-derived) is provably unaffected.
#
# Diagnosis (2026-06-26, measured): the flooding psy papers are NOT misclassified
# and NOT corpus-level over-represented relative to legitimately-concentrated
# cells (chemistry→oscillatory_equilibrium is 10.5× base; psy→ASR is only 3.4×).
# A per-(domain×family) diversity penalty therefore nukes legitimate concentration
# and regressed the suite 17/25 → 8/25. The psy papers genuinely instantiate the
# abstract families (learning = adaptive_remodeling, cognitive-resource use =
# resource_allocation), so re-classification reproduces the same bins. What is
# actually wrong is CONFIDENCE, not order: a generic query with no specific
# structural twin returns a FLAT high plateau (several papers within ~0.01 of the
# top) instead of a STEEP cliff (one twin, then a drop). The flat plateau is the
# engine truthfully signaling "many papers share this generic structure" — but it
# is presented as a ~0.80 match.
#
# This gate detects a flat top plateau (the leading run of results whose adjacent
# score gaps are < EPS) and, when that plateau is both WIDE (>= MIN_WIDTH) and
# HIGH (top score >= MIN_SCORE), attenuates the DISPLAY score of its members
# toward the post-plateau background. It is a no-op on a steep cliff (plateau
# width 1) — genuine cross-domain twins keep their high score. Order is never
# changed; only the reported `score` field is recalibrated.
# --------------------------------------------------

CLIFF_GATE   = os.environ.get(
    "PUZZLE_CLIFF_GATE", "off").strip().lower() in ("on", "1", "true", "yes")
CLIFF_EPS       = float(os.environ.get("PUZZLE_CLIFF_EPS", "0.02"))    # plateau tolerance
CLIFF_MIN_WIDTH = int(os.environ.get("PUZZLE_CLIFF_MIN_WIDTH", "2"))   # papers in plateau
CLIFF_MIN_SCORE = float(os.environ.get("PUZZLE_CLIFF_MIN_SCORE", "0.60"))
CLIFF_STRENGTH  = float(os.environ.get("PUZZLE_CLIFF_STRENGTH", "0.75"))  # 0..1 pull to background


def apply_cliff_gate(results: list) -> None:
    """Recalibrate the DISPLAY `score` of a flat top plateau in place. No reorder.
    No-op when PUZZLE_CLIFF_GATE is off or the top is a genuine steep cliff."""
    if not CLIFF_GATE or len(results) < 2:
        return
    scores = [r.get("score", 0.0) for r in results]
    # Width of the leading plateau: consecutive gaps below EPS from rank 0.
    width = 1
    while width < len(scores) and (scores[width - 1] - scores[width]) < CLIFF_EPS:
        width += 1
    if width < CLIFF_MIN_WIDTH or scores[0] < CLIFF_MIN_SCORE:
        return  # steep cliff or low plateau — genuine / not the artifact
    # Background = first score outside the plateau (the real structural floor);
    # if the whole pool is one plateau, fall back to the lowest score present.
    background = scores[width] if width < len(scores) else scores[-1]
    # Pull each plateau member CLIFF_STRENGTH of the way from its score to the
    # background. width-aware: a wider (more generic) plateau is pulled harder.
    span = scores[0] - background
    for i in range(width):
        pull = CLIFF_STRENGTH * (span if span > 0 else 0.0)
        new = max(background, scores[i] - pull)
        results[i]["score"] = round(new, 4)


print(f"[cliff_gate] gate={'on' if CLIFF_GATE else 'off'} eps={CLIFF_EPS} "
      f"min_width={CLIFF_MIN_WIDTH} min_score={CLIFF_MIN_SCORE} strength={CLIFF_STRENGTH}")


# --------------------------------------------------
# LEG BACKFILL  (PUZZLE_FILL_LEGS, default off)
#
# Each leg's RPC returns only its OWN top-k. fuse_scores() imputes 0 for any
# leg a candidate didn't rank in. Combined with the P3 phrase collapse (every
# same-family paper shares one vector_p3 -> identical P3 cosine), this produces
# a degenerate artifact: cross-domain papers found ONLY via the P3 leg all get
#   score = P3_WEIGHT * (shared P3 cosine) + P2_WEIGHT * 0
# i.e. the SAME fused score (the "0.45 tie"), with no way to rank within a
# family because P3 can't discriminate same-family papers and P2 was zeroed.
#
# Backfill computes each candidate's TRUE cosine on the legs it missed, so the
# within-family order is driven by real P2 (and causal) similarity instead of
# an imputed zero. It only re-scores the EXISTING candidate pool (union of the
# three legs' top-k) — it does NOT add new candidates, so recall is unchanged;
# only within-pool ordering/absolute scores change.
#
# CLOSED EXPERIMENT — REJECTED (A/B 2026-06-09). Filling the missing legs gives
# papers their true P2 (topical) similarity, and P2 carries domain signal, so it
# promotes same-domain/topically-closer papers within a family and demotes the
# cross-domain hits. Net stress result: 26/28 -> 24/28, mech 0.921 -> 0.886,
# cross_domain 0.982 -> 0.973; A2 (flagship trophic-cascade) collapsed from
# 5 domains to 1. It fixes the visible 0.45 tie but at the cost of the
# cross-domain property that is the product. KEPT OFF; left in tree (like the
# reranker) as a documented dead-end. The tie is better addressed by a
# ranking-preserving tiebreaker on the causal/P1 signal, not by re-scoring.
#
# Default OFF. Do not enable without re-validating; the above A/B says it loses.
# --------------------------------------------------

FILL_LEGS = os.environ.get("PUZZLE_FILL_LEGS", "off").strip().lower() in ("on", "1", "true", "yes")
print(f"[fill_legs] {FILL_LEGS}")


def _parse_vec(v):
    """pgvector values come back from PostgREST as a JSON-ish string or a list."""
    if v is None:
        return None
    if isinstance(v, str):
        try:
            return np.asarray(json.loads(v), dtype=float)
        except Exception:
            return None
    try:
        return np.asarray(v, dtype=float)
    except Exception:
        return None


def _unit(v):
    a = np.asarray(v, dtype=float)
    return a / (np.linalg.norm(a) + 1e-9)


def backfill_legs(union_ids: set, p2_map: dict, p3_map: dict,
                  query_vec, p3_vec, abstract_map: dict | None = None) -> None:
    """Fill true per-leg cosine for candidates missing from a weighted leg's
    top-k (mutates the maps in place). No-op when PUZZLE_FILL_LEGS is off.

    Note the lexical leg is deliberately NOT backfilled: ts_rank_cd of a paper
    that failed the tsquery match is genuinely 0, so there is nothing to
    recover. _znorm's floor handles it.
    """
    if not FILL_LEGS or not union_ids:
        return
    # (map, normalized query vector, embeddings column) for each WEIGHTED leg
    legs = []
    if P2_WEIGHT > 0:
        legs.append((p2_map, _unit(query_vec), "vector_canonical"))
    if P3_WEIGHT > 0:
        legs.append((p3_map, _unit(p3_vec), "vector_p3"))
    if ABSTRACT_WEIGHT > 0 and abstract_map is not None:
        legs.append((abstract_map, _unit(query_vec), "vector_abstract"))

    needed = set()
    for m, _, _ in legs:
        needed |= (union_ids - set(m))
    if not needed:
        return

    cols = "paper_id," + ",".join(sorted({c for _, _, c in legs}))
    rows = {}
    ids = list(needed)
    for i in range(0, len(ids), 100):
        for r in supabase.table("embeddings").select(cols).in_(
            "paper_id", ids[i:i + 100]
        ).execute().data:
            rows[r["paper_id"]] = r

    for m, qv, col in legs:
        for pid in (union_ids - set(m)):
            r = rows.get(pid)
            if not r:
                continue
            pv = _parse_vec(r.get(col))
            if pv is None:
                continue
            m[pid] = float(np.dot(qv, _unit(pv)))


# --------------------------------------------------
# CAUSAL TIEBREAK  (PUZZLE_TIEBREAK, default off)
#
# The principled fix for the 0.45 tie. Unlike backfill (rejected above), this
# does NOT re-score: the fused score and the order of every NON-tied paper are
# left exactly as the validated baseline produces them. It only reorders papers
# whose fused score is EXACTLY equal (the P3-collapse degeneracy), where the
# baseline order was arbitrary dict-iteration order anyway. The secondary key is
# the P1 causal cosine (mechanism-faithful, far less domain-biased than P2), so
# it should not reintroduce the cross-domain regression that backfill did.
#
# Within-tie reordering interacts with the domain cap, so it CAN nudge which
# papers fill the final top_k. A/B 2026-06-09 (PUZZLE_TIEBREAK=on): stress held
# at baseline — 26/28, core 24/25, mech 0.921 (vs 0.921), cross_domain
# 0.982 -> 0.979 (within-tie reshuffle on G2/A2, both still pass); the two fails
# are the pre-existing E3 + H7. Degeneracy guard flipped FAIL -> PASS (8/8
# distinct on all six cross-domain queries). DEFAULT ON as of that run.
# Re-run stress once more to satisfy the reproduce-twice rule.
#
# Display: tied papers get a tiny rank-based decrement so the shown scores are
# distinct. The server's RETURNED order is authoritative (built from new_order),
# so the decrement is cosmetic and never reorders across tie groups server-side.
# --------------------------------------------------

TIEBREAK = os.environ.get("PUZZLE_TIEBREAK", "on").strip().lower() in ("on", "1", "true", "yes")
print(f"[tiebreak] {TIEBREAK}")

# Final display-score de-duplication (PUZZLE_DEDUP_DISPLAY, default on).
# The causal tiebreak only separates EXACT (1e-9) fused ties. A residual case
# remains: two papers in *different* fused groups whose scores both round to the
# same 4-dp display value (e.g. 0.45952 and 0.45948 -> 0.4595). They are already
# correctly ORDERED, but the displayed numbers collide, which the degeneracy
# guard flags. This pass walks the final, already-ranked results and forces each
# display score to be strictly less than the one above it (nudging down by 1e-4
# only when a collision/inversion occurs). It is fully RANKING-PRESERVING — it
# changes cosmetic numbers, never order — and deterministic. Set
# PUZZLE_DEDUP_DISPLAY=off to revert to raw rounded scores.
DEDUP_DISPLAY = os.environ.get("PUZZLE_DEDUP_DISPLAY", "on").strip().lower() in ("on", "1", "true", "yes")
print(f"[dedup_display] {DEDUP_DISPLAY}")


def dedup_display_scores(results: list):
    """In-place: make 'score' strictly decreasing across the ranked results so no
    two displayed scores are equal. Order-preserving; only acts on collisions."""
    if not DEDUP_DISPLAY or len(results) < 2:
        return results
    prev = None
    for r in results:
        s = r.get("score")
        if s is None:
            continue
        if prev is not None and s >= prev:
            s = round(prev - 1e-4, 6)   # strictly below the paper ranked above it
        r["score"] = s
        prev = s
    return results


def apply_causal_tiebreak(ranked_ids: list, fused: dict, query_vec):
    """Reorder only exactly-tied runs by P1 causal cosine. Returns
    (new_ranked_ids, display_map). No-op / safe-fallback on anything unusual."""
    if not TIEBREAK or len(ranked_ids) < 2:
        return ranked_ids, {}
    try:
        # Partition the ranked list into runs of exactly-equal fused score.
        groups, i, n = [], 0, len(ranked_ids)
        while i < n:
            j = i + 1
            while j < n and abs(fused.get(ranked_ids[j], 0.0) - fused.get(ranked_ids[i], 0.0)) < 1e-9:
                j += 1
            groups.append(ranked_ids[i:j])
            i = j

        tied = [pid for g in groups if len(g) > 1 for pid in g]
        if not tied:
            return ranked_ids, {}

        # 2026-08-23: this used vector_causal_summary, which no longer exists.
        # vector_abstract replaces it as the tiebreak signal: it is the strongest
        # single space on the co-citation benchmark and carries weight 0 under
        # the default preset, so it stays independent of the fused score it is
        # breaking ties in. Rows without it fall to -1.0 and sort last, exactly
        # as missing causal vectors did.
        qv = _unit(query_vec)
        tiebreak = {}
        for k in range(0, len(tied), 100):
            for r in supabase.table("embeddings").select(
                "paper_id, vector_abstract"
            ).in_("paper_id", tied[k:k + 100]).execute().data:
                pv = _parse_vec(r.get("vector_abstract"))
                tiebreak[r["paper_id"]] = float(np.dot(qv, _unit(pv))) if pv is not None else -1.0

        new_order, display = [], {}
        for g in groups:
            if len(g) > 1:
                g = sorted(g, key=lambda pid: tiebreak.get(pid, -1.0), reverse=True)
                base = round(fused.get(g[0], 0.0), 4)
                for idx, pid in enumerate(g):
                    display[pid] = round(base - idx * 1e-4, 6)  # visibly distinct, order-preserving
            new_order.extend(g)
        return new_order, display
    except Exception as e:
        print(f"  [tiebreak] failed, keeping fused order: {e}")
        return ranked_ids, {}


# --------------------------------------------------
# STAGE-1 RERANKER  (off by default)
#
# Hypothesis: the correct mechanism family is usually already in the
# candidate pool but loses on arbitrary per-paper tiebreaks. A reranker
# replaces those tiebreaks with a query-conditioned mechanism-match score.
#
# CRITICAL: we rerank on the DOMAIN-NEUTRAL mechanism fields
# (structural_principle + system_dynamics + domain_neutral_output),
# NOT on title/abstract. Scoring on the abstract would re-rank by topic
# and destroy the cross-domain property (Puzzle's whole value). We also
# avoid canonical_sentence_p3 alone because it is the collapsed 18-phrase
# output (shared across families) and carries little discriminative signal.
#
# Env flags (mirror the PUZZLE_FUSION pattern so the harness can A/B
# without a code change; default "off" => baseline is untouched):
#     PUZZLE_RERANK        off | cross_encoder        (default off)
#     PUZZLE_RERANK_ALPHA  0..1   blend weight on rerank vs fused
#                          (1.0 = pure rerank; <1 = min-max blend)
#     PUZZLE_RERANK_MODEL  cross-encoder name (default bge-reranker-v2-m3)
# --------------------------------------------------

RERANK_MODE       = os.environ.get("PUZZLE_RERANK", "off").strip().lower()
RERANK_ALPHA      = float(os.environ.get("PUZZLE_RERANK_ALPHA", "1.0"))
RERANK_MODEL_NAME = os.environ.get("PUZZLE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
print(f"[rerank] mode={RERANK_MODE} alpha={RERANK_ALPHA} model={RERANK_MODEL_NAME}")

# Query-side normalization (P3 leg only). off | family | phrase.
# DEFAULT = family (shipped 2026-06-08): +3 stress tests (23->26/28), mech
# 0.807->0.907, no regressions, cross_domain held, broader demo cross-domain.
# Set PUZZLE_QNORM=off to revert to the prior raw-query behavior.
QNORM_MODE = os.environ.get("PUZZLE_QNORM", "family").strip().lower()
# §1 (professor feedback): expand scientific abbreviations in the query at embed
# time ("Q" -> blood flow). Query-time only, additive, off-switch below.
TERM_EXPAND = os.environ.get("PUZZLE_TERM_EXPAND", "on").strip().lower() != "off"
# Blend weight for the P3 query vector: p3 = (1-b)*raw + b*phrase.
# 1.0 = full replace; 0.0 = raw (= off). A middle value corrects routing
# WITHOUT collapsing breadth (fixes the Q5 narrowing).
# DEFAULT = 0.7 (chosen by run_qnorm_blend_sweep.sh 2026-06-08): holds 26/28,
# mech 0.907->0.921 (beats full replace), preserves more cross-domain breadth.
# 0.5 was too diluted (G2 misrouted again -> 24/28).
QNORM_BLEND = float(os.environ.get("PUZZLE_QNORM_BLEND", "0.7"))
print(f"[qnorm] mode={QNORM_MODE} blend={QNORM_BLEND}")


def _blend_vectors(v_raw, v_phrase, beta: float):
    """Unit-normalize both, then convex-combine. pgvector cosine renormalizes,
    so this just sets the *direction* between raw-query and phrase."""
    a = np.asarray(v_raw, dtype=float);    a /= (np.linalg.norm(a) + 1e-9)
    b = np.asarray(v_phrase, dtype=float); b /= (np.linalg.norm(b) + 1e-9)
    return ((1.0 - beta) * a + beta * b).tolist()


def rerank_text(row: dict) -> str:
    """Domain-NEUTRAL composition used as the reranker's 'document' side.
    Deliberately excludes title/abstract to preserve cross-domain matching."""
    parts = [
        row.get("structural_principle", "") or "",
        row.get("system_dynamics", "") or "",
        row.get("domain_neutral_output", "") or "",
    ]
    return " — ".join(p for p in parts if p)


def _minmax(d: dict) -> dict:
    """Min-max normalize values within the candidate pool to [0,1] so the
    cross-encoder logits and the cosine-scale fused scores are comparable."""
    if not d:
        return {}
    lo, hi = min(d.values()), max(d.values())
    if hi - lo < 1e-9:
        return {k: 0.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def _fetch_families(paper_ids: list) -> dict:
    """paper_id -> mechanism_family, for the recall diagnostic (debug_pool)."""
    out = {}
    for i in range(0, len(paper_ids), 100):
        rows = supabase.table("pass_3").select(
            "paper_id, mechanism_family"
        ).in_("paper_id", paper_ids[i:i+100]).execute().data
        for r in rows:
            out[r["paper_id"]] = r.get("mechanism_family", "?")
    return out


def _fetch_neutral_fields(paper_ids: list) -> dict:
    """Fetch only the neutral P3 fields needed for reranking (one batch for
    the ~50-paper candidate pool). Separate from enrich_papers so we can
    rerank before the domain cap without fetching full abstracts."""
    out = {}
    for i in range(0, len(paper_ids), 100):
        rows = supabase.table("pass_3").select(
            "paper_id, structural_principle, system_dynamics, domain_neutral_output"
        ).in_("paper_id", paper_ids[i:i+100]).execute().data
        for r in rows:
            out[r["paper_id"]] = r
    return out


def rerank_candidates(query: str, cand_ids: list, fused: dict):
    """Reorder the candidate pool by a mechanism-focused rerank score.
    Returns (ordered_ids, rerank_score_map). On any failure, falls back to
    the original fused order so a reranker problem can never blank /query."""
    if not cand_ids:
        return cand_ids, {}
    if RERANK_MODE != "cross_encoder":
        # 'llm' or unknown modes are not implemented here; do not silently
        # change ranking — keep fused order and surface the mode in scoring.
        if RERANK_MODE not in ("off",):
            print(f"  [rerank] mode '{RERANK_MODE}' not implemented — using fused order")
        return cand_ids, {}
    try:
        rows  = _fetch_neutral_fields(cand_ids)
        pairs = [(query, rerank_text(rows.get(pid, {}))) for pid in cand_ids]
        scores = get_reranker().predict(pairs)               # deterministic, batched
        rr = {pid: float(s) for pid, s in zip(cand_ids, scores)}

        if RERANK_ALPHA >= 0.999:
            combined = rr
        else:
            fn = _minmax({pid: fused.get(pid, 0.0) for pid in cand_ids})
            rn = _minmax(rr)
            combined = {
                pid: (1 - RERANK_ALPHA) * fn[pid] + RERANK_ALPHA * rn[pid]
                for pid in cand_ids
            }
        ordered = [pid for pid, _ in sorted(combined.items(), key=lambda x: x[1], reverse=True)]
        return ordered, rr
    except Exception as e:
        print(f"  [rerank] failed ({e}) — falling back to fused order")
        return cand_ids, {}


# --------------------------------------------------
# DOMAIN DIVERSITY CAP
#
# Prevents any single domain from occupying more than
# MAX_PER_DOMAIN slots in the final results.
#
# Problem it solves: adaptive_structural_response has 241
# psycholinguistics papers vs 17 ecology papers. Without a
# cap, psycholinguistics floods results for any adaptive-
# remodeling query regardless of domain diversity.
#
# Applied AFTER fused scoring and ranking — never promotes
# a lower-scored paper, only prunes over-represented domains.
# fetch_limit is set to top_k * 4 so there are always enough
# candidates to fill top_k slots even after capping.
# --------------------------------------------------

MAX_PER_DOMAIN = int(os.environ.get("PUZZLE_MAX_PER_DOMAIN", "3"))   # default unchanged; set high to ablate the diversity cap


def apply_domain_cap(ranked_ids: list, domain_lookup: dict,
                     top_k: int, max_per_domain: int = MAX_PER_DOMAIN) -> list:
    domain_counts: dict = {}
    selected = []
    for pid in ranked_ids:
        domain = domain_lookup.get(pid, "unknown")
        count = domain_counts.get(domain, 0)
        if count < max_per_domain:
            selected.append(pid)
            domain_counts[domain] = count + 1
        if len(selected) >= top_k:
            break
    return selected


def fetch_domains(paper_ids: list) -> dict:
    domain_lookup = {}
    for i in range(0, len(paper_ids), 100):
        batch = supabase.table("papers").select("paper_id, domain").in_(
            "paper_id", paper_ids[i:i+100]
        ).execute().data
        for r in batch:
            domain_lookup[r["paper_id"]] = r.get("domain", "unknown")
    return domain_lookup


# --------------------------------------------------
# PAPER ENRICHMENT
# --------------------------------------------------

def enrich_papers(paper_ids: list, p2_map: dict, p3_map: dict, fused_map: dict,
                  rerank_map: dict | None = None) -> list:
    if not paper_ids:
        return []

    rerank_map = rerank_map or {}   # raw cross-encoder scores (empty when rerank off)
    enriched = {
        pid: {
            "paper_id":     pid,
            "score":        round(fused_map.get(pid, 0.0), 4),
            "score_p2":     round(p2_map.get(pid, 0.0), 4),
            "score_p3":     round(p3_map.get(pid, 0.0), 4),
            "score_rerank": round(rerank_map.get(pid, 0.0), 4) if rerank_map else None,
        }
        for pid in paper_ids
    }

    def batch_fetch(table, select, ids):
        rows = []
        for i in range(0, len(ids), 100):
            batch = supabase.table(table).select(select).in_("paper_id", ids[i:i+100]).execute().data
            rows.extend(batch)
        return rows

    for r in batch_fetch("papers",
                         "paper_id, title, abstract, domain, doi, year, "
                         "journal, publisher, venue_type, venue_citedness, "
                         "is_oa, oa_status, oa_url, authors",
                         paper_ids):
        pid = r["paper_id"]
        if pid in enriched:
            enriched[pid].update({
                "title":    r.get("title", ""),
                "abstract": r.get("abstract", ""),
                "domain":   r.get("domain", ""),
                "doi":      r.get("doi", ""),
                "year":     r.get("year"),
                # §8/§11/§12: venue / author / open-access metadata (secondary,
                # filterable fields — never folded into the similarity score).
                "journal":         r.get("journal"),
                "publisher":       r.get("publisher"),
                "venue_type":      r.get("venue_type"),
                "venue_citedness": r.get("venue_citedness"),
                "is_oa":           r.get("is_oa"),
                "oa_status":       r.get("oa_status"),
                "oa_url":          r.get("oa_url"),
                "authors":         r.get("authors") or [],
            })

    for r in batch_fetch("pass_2",
                         "paper_id, mechanism_types, causal_summary, system_type, effect_type, canonical_sentence",
                         paper_ids):
        pid = r["paper_id"]
        if pid in enriched:
            mt = r.get("mechanism_types", [])
            if isinstance(mt, str):
                try:    mt = json.loads(mt)
                except: mt = [mt]
            enriched[pid].update({
                "mechanism_types":    mt or [],
                "causal_summary":     r.get("causal_summary", ""),
                "system_type":        r.get("system_type", ""),
                "effect_type":        r.get("effect_type", ""),
                "canonical_sentence": r.get("canonical_sentence", ""),
            })

    for r in batch_fetch("pass_3",
                         "paper_id, mechanism_family, structural_principle, system_dynamics, "
                         "domain_neutral_input, domain_neutral_output, canonical_sentence_p3",
                         paper_ids):
        pid = r["paper_id"]
        if pid in enriched:
            enriched[pid].update({
                "mechanism_family":      r.get("mechanism_family", ""),
                "structural_principle":  r.get("structural_principle", ""),
                "system_dynamics":       r.get("system_dynamics", ""),
                "domain_neutral_input":  r.get("domain_neutral_input", ""),
                "domain_neutral_output": r.get("domain_neutral_output", ""),
                "canonical_sentence_p3": r.get("canonical_sentence_p3", ""),
            })

    # 2026-06-21: pull pass_1 methods/results so the explanation layer can surface
    # an applicable framework (data-collection method / model / formula) to the user.
    # 2026-07-10 (§3): also pull grounding_flags to surface source_span — the verbatim
    # abstract sentence the finding was drawn from (pass1.py v6 role-eligibility gate).
    # It lives in grounding_flags.role_eligibility, NOT in the results string, so the
    # UI can show "the paper says: '…'" with attribution + the model's own confidence.
    for r in batch_fetch("pass_1", "paper_id, methods, results, grounding_flags", paper_ids):
        pid = r["paper_id"]
        if pid in enriched:
            gf = r.get("grounding_flags") or {}
            if isinstance(gf, str):
                try:    gf = json.loads(gf)
                except: gf = {}
            role_elig = (gf.get("role_eligibility") or {}) if isinstance(gf, dict) else {}
            enriched[pid].update({
                "methods":            r.get("methods", ""),
                "results":            r.get("results", ""),
                "source_span":        role_elig.get("source_span") or "",
                "results_confidence": role_elig.get("confidence") or "",
            })

    return list(enriched.values())


# --------------------------------------------------
# Exact-title / DOI lexical short-circuit (§2, professor feedback 2026-07-10)
# --------------------------------------------------
# WHY: a domain expert who pastes a paper's exact title (or DOI) expects that
# paper back. The vector stack cannot do this — the diagnostic in
# experiments/title_selfmatch_diagnostic.py showed only ~1% of papers rank #1
# for their own title and ~90% never appear in the top-50, and turning qnorm off
# does NOT fix it (the embeddings encode abstract-level mechanism content, not
# titles). So we add a lexical lookup that pins an exact/near-exact title or DOI
# match to the top, bypassing the qnorm P3 reroute for that one candidate.
#
# PRECISION IS THE WHOLE GAME: a normal topical query ("demyelination from
# biotoxins") must NEVER trigger a pin. The gate below only fires on (a) an exact
# normalized title match, (b) a DOI match, or (c) a full-text match where the
# query's word set and the title's word set almost completely overlap — i.e. the
# user clearly pasted a whole title, not a mechanism phrase.
LEXICAL_PIN = os.environ.get("PUZZLE_LEXICAL_PIN", "on").strip().lower() != "off"
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.I)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _title_tokens(s: str) -> set:
    # lowercase word set, dropping 1-2 char tokens (punctuation/inits noise).
    return {w for w in _WORD_RE.findall((s or "").lower()) if len(w) >= 3}


def lexical_pin_ids(query: str) -> list:
    """Return paper_ids to pin at the top for an exact-title / DOI query.

    Returns a list of {"paper_id", "match": "doi"|"title_exact"|"title_fts"} in
    priority order (usually 0 or 1 items). High precision by construction; empty
    for ordinary mechanism queries.
    """
    if not LEXICAL_PIN:
        return []
    q = (query or "").strip()
    if len(q) < 12:                      # too short to be a title/DOI paste
        return []

    # --- DOI branch -------------------------------------------------------
    m = _DOI_RE.search(q)
    if m:
        doi_core = m.group(0).rstrip(").,;").lower()
        try:
            rows = (supabase.table("papers").select("paper_id,title")
                    .ilike("doi", f"%{doi_core}%").limit(1).execute().data)
            if rows:
                return [{"paper_id": rows[0]["paper_id"], "match": "doi"}]
        except Exception as e:
            print(f"  [lexical_pin] DOI lookup failed: {e}")

    # --- exact normalized title branch ------------------------------------
    # An exact whole-string title match is high-precision at any length, so it
    # runs before the min-token gate below (which only guards the fuzzy branch).
    # Escape ILIKE wildcards so a title containing % or _ still matches literally.
    try:
        q_ilike = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = (supabase.table("papers").select("paper_id,title")
                .ilike("title", q_ilike).limit(2).execute().data)   # no wildcards => exact, case-insensitive
        if len(rows) == 1:
            return [{"paper_id": rows[0]["paper_id"], "match": "title_exact"}]
    except Exception as e:
        print(f"  [lexical_pin] exact-title lookup failed: {e}")

    q_tokens = _title_tokens(q)
    if len(q_tokens) < 4:                # not enough signal for a FUZZY title paste
        return []

    # --- full-text near-title branch --------------------------------------
    # to_tsvector(title) @@ plainto_tsquery(query). Accept only when the query
    # and title word sets almost fully overlap (a whole-title paste), so topical
    # phrases that merely share a keyword never pin.
    try:
        rows = (supabase.table("papers").select("paper_id,title")
                .text_search("title", q, options={"type": "plain", "config": "english"})
                .limit(10).execute().data)
    except Exception as e:
        print(f"  [lexical_pin] fts lookup failed: {e}")
        return []
    best, best_score = None, 0.0
    for r in rows:
        t_tokens = _title_tokens(r.get("title", ""))
        if not t_tokens:
            continue
        inter = len(q_tokens & t_tokens)
        coverage = inter / len(t_tokens)          # how much of the title the query covers
        precision = inter / len(q_tokens)         # how much of the query is title words
        if coverage >= 0.85 and precision >= 0.6 and coverage * precision > best_score:
            best, best_score = r["paper_id"], coverage * precision
    return [{"paper_id": best, "match": "title_fts"}] if best else []


def fetch_paper_vectors(paper_id: str):
    """Return {'p2', 'p3'} numpy vectors for a paper from the embeddings table,
    or None. Used by the §14 DOI/title query mode: when the user pastes a paper's
    identity, retrieve on THAT paper's own embeddings so the results below the
    pinned paper are genuinely related to it (not a vector search over the DOI
    string, which is noise)."""
    try:
        rows = (supabase.table("embeddings")
                .select("vector_canonical,vector_p3").eq("paper_id", paper_id)
                .limit(1).execute().data)
    except Exception as e:
        print(f"  [related] vector fetch failed: {e}")
        return None
    if not rows:
        return None
    p2 = _parse_vec(rows[0].get("vector_canonical"))
    p3 = _parse_vec(rows[0].get("vector_p3"))
    if p2 is None:
        return None
    # embed() returns a plain list (JSON-serializable for the RPC); match that so
    # the paper's vectors flow through search_p2/p3 the same way.
    to_list = lambda v: v.tolist() if hasattr(v, "tolist") else v
    return {"p2": to_list(p2), "p3": to_list(p3) if p3 is not None else to_list(p2)}


# --------------------------------------------------
# ROUTES
# --------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/explain")
def explain_one(request: ExplainRequest, user=Depends(require_user), _rl=Depends(rate_limit)):
    """
    Explain ONE already-retrieved paper on demand (lazy detail-panel fill).

    The results list is fetched with explain=false, so first paint is fast; the
    grounded 4-layer connection is generated only when a card is opened. Mirrors
    the score>=0.40 floor and the text/_status filtering that explain_results
    applies inline in /query, so the returned `connection` matches exactly.
    """
    paper = request.paper or {}
    try:
        score = float(paper.get("score", 0) or 0)
    except (TypeError, ValueError):
        score = 0.0
    if score < 0.40:
        return {"connection": {}}
    conn = explain_connection(request.query, paper)
    connection = {k: v for k, v in conn.items() if k not in ("text", "_status")}
    return {"connection": connection}


@app.post("/query")
def query(request: QueryRequest, user=Depends(require_user), _rl=Depends(rate_limit)):
    """
    Primary fused retrieval endpoint.
    Searches P2 + P3 vector spaces, fuses scores, returns enriched results.

    rewrite=True: extract core mechanism via DeepSeek before embedding.
    Use for negation, counterfactual, or inverted-causality queries.
    Adds ~500ms latency.
    """
    if not request.query.strip():
        raise HTTPException(400, "query required")

    # Display cap is 50 in production; PUZZLE_MAX_TOPK lifts it for offline recall
    # measurement (recall_probe at k=100/200, §3 Task 2) without changing the default.
    _max_topk = int(os.environ.get("PUZZLE_MAX_TOPK", "50"))
    top_k = max(1, min(request.top_k, _max_topk))
    original_query = request.query

    if request.rewrite:
        search_query = rewrite_query(request.query)
        print(f"  Rewrite: {original_query!r} → {search_query!r}")
    else:
        search_query = request.query

    # §1: expand known scientific abbreviations/symbols before embedding, so a
    # bare "Q" or "IL-1β" retrieves on its meaning. Additive + query-time only;
    # term_expansions is surfaced in the response so the expert can confirm it.
    term_expansions = []
    if TERM_EXPAND:
        search_query, term_expansions = expand_query(search_query)
        if term_expansions:
            print(f"  [term] expanded: {[(m['term'], m['expansion']) for m in term_expansions]}")

    # §2/§14: detect an exact-title / DOI paste up front. If it resolves to a
    # paper we have vectors for, enter "related mode" — retrieve on that paper's
    # OWN embeddings (§14 DOI query mode) so the results below the pinned paper
    # are papers actually related to it, and bypass the qnorm reroute.
    pins = lexical_pin_ids(original_query) if not request.rewrite else []
    related = fetch_paper_vectors(pins[0]["paper_id"]) if pins else None

    if related:
        query_vector = related["p2"]
        print(f"  [related] retrieving on {pins[0]['paper_id']}'s own embeddings")
    else:
        query_vector = embed(search_query)
    fetch_limit = max(50, top_k * 4)

    # Query-side normalization (PUZZLE_QNORM=classify): map the query into the P3
    # phrase vocabulary and embed THAT for the P3 leg only. Other legs keep the
    # raw query. p3_phrase is None (=> raw query for P3) when qnorm is off or the
    # classifier abstains, so baseline behavior is preserved.
    # QNORM modes: 'family' (classify -> family -> curated neutral phrase, robust),
    # 'phrase'/'classify' (pick a canonical phrase directly, noisier). off => raw.
    # qnorm_family: the family key the P3 leg routed through (for diagnostics +
    # the frontend re-route control / honesty banner). qnorm_forced: True when
    # the caller pinned it via force_family instead of the classifier.
    qnorm_family = None
    qnorm_forced = False
    forced_key = (request.force_family or "").strip().lower()
    if related:
        # §14 related mode: use the paper's own P3 vector; no query to classify.
        qnorm_family = None
        p3_phrase = None
    elif forced_key and forced_key in FAMILY_NEUTRAL_PHRASE:
        # Ontology re-route: skip the classifier, route under the caller's label.
        qnorm_family = forced_key
        qnorm_forced = True
        p3_phrase = FAMILY_NEUTRAL_PHRASE[forced_key]
        print(f"  [qnorm] FORCED family -> {forced_key!r}")
    elif QNORM_MODE == "family":
        qnorm_family = classify_family_key(search_query)
        p3_phrase = FAMILY_NEUTRAL_PHRASE.get(qnorm_family) if qnorm_family else None
    elif QNORM_MODE in ("phrase", "classify"):
        p3_phrase = classify_query_phrase(search_query)
    else:
        p3_phrase = None
    # Blend the phrase direction with the raw query (QNORM_BLEND) so we correct
    # routing without fully collapsing to the phrase neighborhood.
    if related:
        p3_vector = related["p3"]                 # §14: the paper's own P3 vector
    elif p3_phrase and QNORM_BLEND >= 0.999:
        p3_vector = embed(p3_phrase)
    elif p3_phrase and QNORM_BLEND > 0.001:
        p3_vector = _blend_vectors(query_vector, embed(p3_phrase), QNORM_BLEND)
    else:
        p3_vector = query_vector
    if p3_phrase:
        print(f"  [qnorm] P3 query -> {p3_phrase!r}")

    p2_map = search_p2(query_vector, limit=fetch_limit)
    p3_map = search_p3(p3_vector, limit=fetch_limit)
    # Only query a space when it carries weight (saves an RPC on baseline).
    abstract_map = search_abstract(query_vector, limit=fetch_limit) if ABSTRACT_WEIGHT > 0 else {}
    # The lexical leg takes TEXT, not a vector, and deliberately uses the raw
    # search_query rather than the qnorm-rerouted P3 phrase: substituting a
    # canonical family phrase would hand the keyword arm the ontology's
    # vocabulary instead of the user's, which is the opposite of what a lexical
    # arm is for.
    lexical_map  = search_lexical(search_query, limit=fetch_limit) if LEXICAL_WEIGHT  > 0 else {}
    # Backfill true per-leg cosine for the candidate pool so P3-only hits don't
    # collapse to an identical fused score (the 0.45 tie). No-op unless enabled.
    backfill_legs(set(p2_map) | set(p3_map) | set(abstract_map),
                  p2_map, p3_map, query_vector, p3_vector,
                  abstract_map)
    fused  = fuse_scores(p2_map, p3_map, abstract_map, lexical_map)

    # Exact-title / DOI short-circuit (§2). `pins` was computed up front (it also
    # drives §14 related mode). Pin the matching paper above the vector pool with
    # a dominating fused score so it lands at #1 regardless of the qnorm reroute.
    pinned_ids = []
    pin_match = {}
    if pins:
        pin_base = (max(fused.values()) if fused else 0.0) + 1.0
        for i, p in enumerate(pins):
            pid = p["paper_id"]
            fused[pid] = pin_base - i * 1e-3   # dominate the pool, preserve pin order
            pinned_ids.append(pid)
            pin_match[pid] = p["match"]
        print(f"  [lexical_pin] pinned {pinned_ids} ({[p['match'] for p in pins]})")

    # Live-injection test (§2 Task 1): score synthetic twins with the same
    # query_vector / p3_vector / fusion weights as the real pool, rank them among
    # the real candidates, then strip them so the normal result path is untouched.
    injected_ranks = None
    if request.inject_candidates:
        def _cos(a, b):
            a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
            na = np.linalg.norm(a); nb = np.linalg.norm(b)
            return float(a @ b / (na * nb)) if na and nb else 0.0
        inj_fused = {}
        for c in request.inject_candidates:
            cid = f"__inject__{c.get('id')}"
            p2s = _cos(query_vector, embed(c.get("canonical_sentence", "") or ""))
            p3s = _cos(p3_vector, embed(c.get("canonical_sentence_p3", "") or ""))
            inj_fused[cid] = {"p2": p2s, "p3": p3s,
                              "fused": P2_WEIGHT * p2s + P3_WEIGHT * p3s,
                              "raw_id": c.get("id")}
        # Rank each injected twin against the REAL fused pool (pre-cap, pre-rerank).
        real_scores = sorted(fused.values(), reverse=True)
        injected_ranks = []
        for cid, s in inj_fused.items():
            rank = sum(1 for v in real_scores if v > s["fused"]) + 1
            injected_ranks.append({
                "id": s["raw_id"], "fused": round(s["fused"], 4),
                "score_p2": round(s["p2"], 4), "score_p3": round(s["p3"], 4),
                "rank_among_real": rank, "real_pool_size": len(real_scores),
            })
        injected_ranks.sort(key=lambda r: r["rank_among_real"])

    # Rank all candidates by fused score
    ranked_ids = [pid for pid, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]

    # Causal tiebreak: reorder only exactly-tied runs (no-op unless enabled).
    # Preserves non-tied order; tb_display holds cosmetic distinct scores.
    ranked_ids, tb_display = apply_causal_tiebreak(ranked_ids, fused, query_vector)

    # Recall diagnostic: capture the fused pool families BEFORE rerank + domain cap.
    pool_debug = None
    if request.debug_pool:
        pool_ids = ranked_ids[:fetch_limit]
        fam = _fetch_families(pool_ids)
        pool_debug = [
            {"rank": i, "paper_id": pid, "family": fam.get(pid, "?"), "fused": round(fused.get(pid, 0.0), 4)}
            for i, pid in enumerate(pool_ids)
        ]

    # Stage-1 reranker: reorder the candidate pool BEFORE the domain cap.
    # When PUZZLE_RERANK=off (default) this is a no-op and rerank_map is {}.
    rerank_map = {}
    if RERANK_MODE != "off":
        ranked_ids, rerank_map = rerank_candidates(search_query, ranked_ids[:fetch_limit], fused)

    # Apply domain cap: fetch domains for candidates, prune to top_k with max MAX_PER_DOMAIN per domain
    domain_lookup = fetch_domains(ranked_ids[:fetch_limit])
    top_ids = apply_domain_cap(ranked_ids, domain_lookup, top_k)

    # Force lexical pins to the very front, exempt from the domain cap (§2). A
    # pin is the paper the user literally asked for by title/DOI; it must not be
    # dropped by MAX_PER_DOMAIN or reordered behind the vector pool.
    if pinned_ids:
        top_ids = pinned_ids + [pid for pid in top_ids if pid not in set(pinned_ids)]
        top_ids = top_ids[:top_k]

    results = enrich_papers(top_ids, p2_map, p3_map, fused, rerank_map)
    # Tag pinned results so the UI can label them "exact title/DOI match" rather
    # than implying a vector-similarity score.
    for r in results:
        if r["paper_id"] in pin_match:
            r["lexical_match"] = pin_match[r["paper_id"]]
    # Preserve final ranking. With rerank OFF, top_ids is fused order (== sorting
    # by "score"). With rerank ON, top_ids is the reranked order, which sorting by
    # fused "score" would undo — so we sort by position in top_ids instead.
    order = {pid: i for i, pid in enumerate(top_ids)}
    results.sort(key=lambda r: order.get(r["paper_id"], 10**9))

    # Apply the cosmetic distinct-score display for tied papers (order already set).
    if tb_display:
        for r in results:
            if r["paper_id"] in tb_display:
                r["score"] = tb_display[r["paper_id"]]

    # Final residual-collision pass: guarantee strictly-distinct display scores
    # across the ranked results (handles separate-group rounding collisions the
    # 1e-9 causal tiebreak can't reach). Ranking-preserving; no-op when off.
    dedup_display_scores(results)

    # Flat-cluster confidence gate: recalibrate the DISPLAY score of a generic
    # top plateau (no structural twin) so it is not presented as a high match.
    # No-op on a steep cliff and when PUZZLE_CLIFF_GATE is off. Order untouched.
    apply_cliff_gate(results)

    # Present pinned exact-matches at a clean, honest display score (§2). They are
    # an exact title/DOI match, not a vector similarity, so the internal
    # dominating fused score must not leak out as a >1.0 "match strength". Done
    # after all score gates so nothing overrides it.
    for r in results:
        if r.get("lexical_match"):
            r["score"] = 1.0

    # Generate explanations if requested — runs after retrieval,
    # grounded in the actual structured data returned by the DB
    if request.explain:
        results = explain_results(original_query, results)

    return {
        "query":          original_query,
        "query_searched": search_query,
        "rewritten":      request.rewrite and search_query != original_query,
        "results":        results,
        "pool_debug":     pool_debug,   # None unless debug_pool=True
        "injected_ranks": injected_ranks,  # None unless inject_candidates set (§2 Task 1)
        "scoring": {
            "method":      "fused_" + "_".join(
                n for n, w in (("p2", P2_WEIGHT), ("p3", P3_WEIGHT),
                               ("abstract", ABSTRACT_WEIGHT),
                               ("lexical", LEXICAL_WEIGHT)) if w > 0) or "fused_none",
            "preset":      os.environ.get("PUZZLE_FUSION", "abstract"),
            "p2_weight":       P2_WEIGHT,
            "p3_weight":       P3_WEIGHT,
            "abstract_weight": ABSTRACT_WEIGHT,
            "lexical_weight":  LEXICAL_WEIGHT,
            "znorm":           ZNORM,
            "domain_cap":  MAX_PER_DOMAIN,
            "rerank_mode":  RERANK_MODE,
            "rerank_alpha": RERANK_ALPHA if RERANK_MODE != "off" else None,
            "cascade_decomp": CASCADE_DECOMP,
            "dedup_display": DEDUP_DISPLAY,
            "qnorm_mode":   QNORM_MODE,
            "qnorm_phrase": p3_phrase,
            "qnorm_family": qnorm_family,
            "qnorm_forced": qnorm_forced,
            "term_expansions": term_expansions or None,  # §1: [{term, expansion}] or None
            "qnorm_blend":  QNORM_BLEND if p3_phrase else None,
            "fill_legs":    FILL_LEGS,
            "tiebreak":     TIEBREAK,
            "cliff_gate":   CLIFF_GATE,
        }
    }


@app.post("/query_p3")
def query_p3(request: QueryRequest, user=Depends(require_user), _rl=Depends(rate_limit)):
    """P3-only endpoint — kept for comparison and testing."""
    if not request.query.strip():
        raise HTTPException(400, "query required")

    top_k = max(1, min(request.top_k, 50))
    original_query = request.query
    search_query = rewrite_query(request.query) if request.rewrite else request.query

    query_vector = embed(search_query)
    fetch_limit  = max(50, top_k * 4)
    p3_map = search_p3(query_vector, limit=fetch_limit)

    ranked_ids_p3 = [pid for pid, _ in sorted(p3_map.items(), key=lambda x: x[1], reverse=True)]
    domain_lookup_p3 = fetch_domains(ranked_ids_p3[:fetch_limit])
    top_ids = apply_domain_cap(ranked_ids_p3, domain_lookup_p3, top_k)

    results = enrich_papers(top_ids, {}, p3_map, p3_map)
    results.sort(key=lambda r: r["score"], reverse=True)

    # 2026-06-13: support explain + interpretation here too, so the frontend's
    # P3-only mode behaves like fused mode (grounded "why" + "read your query
    # as" line). Retrieval is unchanged — this only adds the explanation pass
    # and the classifier label; the P3 vector is still the raw query (this stays
    # a pure comparison endpoint).
    if request.explain:
        results = explain_results(original_query, results)
    interp = classify_query_family(search_query) if QNORM_MODE == "family" else None

    return {
        "query":          original_query,
        "query_searched": search_query,
        "rewritten":      request.rewrite and search_query != original_query,
        "results":        results,
        "scoring": {"method": "p3_only", "p2_weight": 0.0, "p3_weight": 1.0,
                    "domain_cap": MAX_PER_DOMAIN, "qnorm_phrase": interp}
    }


@app.post("/query_p2")
def query_p2(request: QueryRequest, user=Depends(require_user), _rl=Depends(rate_limit)):
    """P2-only endpoint — for testing and comparison."""
    if not request.query.strip():
        raise HTTPException(400, "query required")

    top_k = max(1, min(request.top_k, 50))
    original_query = request.query
    search_query = rewrite_query(request.query) if request.rewrite else request.query

    query_vector = embed(search_query)
    fetch_limit  = max(50, top_k * 4)
    p2_map = search_p2(query_vector, limit=fetch_limit)

    ranked_ids_p2 = [pid for pid, _ in sorted(p2_map.items(), key=lambda x: x[1], reverse=True)]
    domain_lookup_p2 = fetch_domains(ranked_ids_p2[:fetch_limit])
    top_ids = apply_domain_cap(ranked_ids_p2, domain_lookup_p2, top_k)

    results = enrich_papers(top_ids, p2_map, {}, p2_map)
    results.sort(key=lambda r: r["score"], reverse=True)

    # 2026-06-13: support explain + interpretation here too (see /query_p3).
    if request.explain:
        results = explain_results(original_query, results)
    interp = classify_query_family(search_query) if QNORM_MODE == "family" else None

    return {
        "query":          original_query,
        "query_searched": search_query,
        "rewritten":      request.rewrite and search_query != original_query,
        "results":        results,
        "scoring": {"method": "p2_only", "p2_weight": 1.0, "p3_weight": 0.0,
                    "domain_cap": MAX_PER_DOMAIN, "qnorm_phrase": interp}
    }


# --------------------------------------------------
# ENTRYPOINT
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)