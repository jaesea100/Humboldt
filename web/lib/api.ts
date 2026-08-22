// ---------------------------------------------------------------------------
// Client for the Puzzle backend (FastAPI — see server.py at repo root).
//
// The base URL is read from NEXT_PUBLIC_API_URL and falls back to the local
// dev server. To run end-to-end locally:
//   1. From the repo root:  uvicorn server:app --port 8000   (the backend)
//   2. In web/:             npm run dev                        (this frontend)
// Set NEXT_PUBLIC_API_URL in web/.env.local (see .env.local.example) once the
// backend is deployed (e.g. the Railway URL).
//
// VERSION LOG
//   2026-06-13  Phase 1 (truthfulness). searchPapers() now forwards `explain`
//               and `rewrite` to /query. The real 4-layer `connection`
//               (mechanism_paper / shared_class / boundary / hypothesis,
//               server.py explain_connection) and the flat `explanation`
//               string are now carried through adaptPaper() onto Result, so
//               the detail panel can render the backend's grounded reasoning
//               instead of hardcoded copy. See APP_VIEW_AUDIT.md Part 4.
//   2026-06-13  Phase 4. searchPapers now returns SearchResponse { results,
//               interpretation } — interpretation comes from the already-
//               present scoring.qnorm_phrase (no backend change). adaptPaper
//               also carries the previously-dropped neutral input/output,
//               system_dynamics, structural_principle and per-leg scores
//               (score_p2/p3/causal/rerank) for the detail pane.
//   2026-06-13  Removed Surprise (degenerate for P3-only cross-domain sets).
//               Added retrieval `mode` (fused | p2 | p3) → routes to /query,
//               /query_p2, /query_p3.
// ---------------------------------------------------------------------------

// Falls back to the deployed Railway backend (a public URL) so the site works
// even if the build host doesn't inject NEXT_PUBLIC_API_URL. For local backend
// work, set NEXT_PUBLIC_API_URL=http://localhost:8000 in web/.env.local.
export const API_BASE =
  (process.env.NEXT_PUBLIC_API_URL || "https://puzzle-production-25f3.up.railway.app").replace(/\/$/, "");

// ---- Backend response shape (server.py /query -> enrich_papers) -----------
export interface BackendPaper {
  paper_id: number | string;
  score: number;
  score_p2?: number;
  score_p3?: number;
  score_causal?: number;
  score_rerank?: number | null;
  title?: string;
  abstract?: string;
  domain?: string;
  doi?: string;
  year?: number | null;
  mechanism_types?: string[];
  mechanism_family?: string;
  causal_summary?: string;
  structural_principle?: string;
  canonical_sentence?: string;
  canonical_sentence_p3?: string;
  // pass_1 fields surfaced 2026-07-10 (professor feedback §3/§5/§7):
  //   methods            — the specific technique used (pass_1.methods)
  //   results            — the single most important finding, as a string
  //   source_span        — verbatim abstract sentence the finding was drawn from
  //                        (grounding_flags.role_eligibility.source_span); powers the
  //                        "the paper says: '…'" quote-with-attribution surface.
  //   results_confidence — the model's own HIGH/LOW confidence in that finding.
  methods?: string;
  results?: string;
  source_span?: string;
  results_confidence?: string;
  // Set (2026-07-10, §2) when this paper was pinned by the exact-title / DOI
  // lexical short-circuit rather than vector similarity. "" / undefined for
  // ordinary vector results. Lets the UI label it honestly as an exact match.
  lexical_match?: "title_exact" | "title_fts" | "doi" | string;
  // §8/§11/§12 (2026-07-10): venue / author / open-access metadata, backfilled
  // from OpenAlex. Secondary, filterable — never part of the similarity score.
  journal?: string | null;
  publisher?: string | null;
  venue_type?: string | null;
  venue_citedness?: number | null;   // OpenAlex 2yr mean citedness (venue quality)
  is_oa?: boolean | null;
  oa_status?: string | null;         // gold | green | hybrid | bronze | closed
  oa_url?: string | null;            // link to a free full text, when any
  authors?: string[];
  // Domain-neutral structural fields from pass_3 (Phase 4): these make the
  // detail pane's "why" concrete without leaking domain vocabulary.
  system_dynamics?: string;
  domain_neutral_input?: string;
  domain_neutral_output?: string;
  // Present only when the request was made with explain=true (server.py
  // explain_results). `connection` holds the disciplined 4-layer chain;
  // `explanation` is a flat-string rendering kept for back-compat. Papers
  // that score < 0.40 or that abstain return an empty connection ({}).
  connection?: BackendConnection;
  explanation?: string;
}

// One disciplined, grounded explanation of why a paper matched a query.
// Field meanings (server.py EXPLAIN_PROMPT):
//   mechanism_query — the causal chain implied by the user's query, their terms
//   mechanism_paper — the paper's own concrete causal chain (from its abstract)
//   shared_class    — both chains compressed into neutral systems primitives
//   boundary        — where the analogy breaks (honest limitation)
//   hypothesis      — a falsifiable prediction in the user's domain
// Any field may be absent when the model abstains; never assume all five exist.
export interface BackendConnection {
  mechanism_query?: string;
  mechanism_paper?: string;
  shared_class?: string;
  boundary?: string;
  framework?: string;
  hypothesis?: string;
  // 2026-07-02: adversarial grounding gate (verify_hook.py). Runs on every
  // connection above the explain floor, not just outreach candidates — see
  // docs/decisions/IMPLEMENTATION_PLAN_grounding_provenance_2026-07-02.md.
  // "HOOK" = the bridge survived an independent, skeptical read of the
  // abstract; "HOLD" = it didn't (surface vocabulary only, or an invented
  // claim not in the source). Absent on older cached results.
  disposition?: "HOOK" | "HOLD";
  verify?: {
    relevant_differences?: string[];
    structural_or_surface?: "STRUCTURAL" | "SURFACE" | null;
    framework_supported?: "SUPPORTED" | "INVENTED" | null;
    verdict?: "GROUNDED" | "SURFACE_ONLY" | "UNSUPPORTED_CLAIM";
    reason?: string;
  };
}

export interface BackendQueryResponse {
  query: string;
  results: BackendPaper[];
  // scoring.qnorm_phrase carries the plain-ish neutral phrase the query was
  // classified into (server.py classify_query_family). Used for the
  // query-interpretation line. May be null when classification abstained.
  // qnorm_family is the family KEY the P3 leg routed through (or null when the
  // classifier abstained); qnorm_forced is true when the caller pinned it via
  // force_family. Both added 2026-06-16 for the live re-route + honesty banner.
  scoring?: {
    qnorm_phrase?: string | null;
    qnorm_family?: string | null;
    qnorm_forced?: boolean;
    // §1 (2026-07-10): scientific abbreviations expanded at query time, or null.
    term_expansions?: TermExpansion[] | null;
    [k: string]: unknown;
  };
}

// One expanded abbreviation surfaced to the user, e.g. { term: "Q",
// expansion: "blood flow" }. So an expert can confirm their shorthand was read
// correctly (§1). See server.py terminology.expand_query.
export interface TermExpansion {
  term: string;
  expansion: string;
}

// What searchPapers returns: the adapted results plus a query-level
// interpretation string (or null). Bundled so the UI can show "Puzzle read
// your query as …" without a second request. (Phase 4)
export interface SearchResponse {
  results: Result[];
  interpretation: string | null;
  // The mechanism family the query routed into (key, e.g. "cascading_amplification"),
  // or null when the backend abstained. Drives the live re-route control and the
  // thin-corpus honesty banner. familyForced is true when the user pinned it.
  family: string | null;
  familyForced: boolean;
  // §1: abbreviations the backend expanded before embedding (e.g. Q → blood flow).
  // Empty when none fired. Shown so the expert can confirm the parse.
  termExpansions: TermExpansion[];
}

// The structured fields POST /explain needs to ground one connection. A direct
// subset of BackendPaper, carried onto Result so a card-open can request its
// explanation without re-fetching. (2026-07-14 lazy-explain.)
export interface ExplainSource {
  paper_id: number | string;
  score: number;
  title: string;
  domain: string;
  abstract: string;
  methods: string;
  results: string;
  causal_summary: string;
  mechanism_family: string;
  structural_principle: string;
  domain_neutral_input: string;
  domain_neutral_output: string;
}

// ---- Frontend Result shape (structurally mirrors app/app/page.tsx) --------
export interface Result {
  id: number;
  field: string;
  crossDomain: boolean;
  score: number;
  year: number;
  title: string;
  abstract: string;
  plain: string;
  cite: string;
  mechanism: string[];
  url: string;
  whyMatched: string;
  // The backend's real, grounded explanation (only populated when the query
  // was run with explain=true and the paper cleared the 0.40 explain floor).
  // Empty object when unavailable — the UI must render nothing rather than
  // invent copy. Replaces the previously hardcoded detail-panel text.
  connection: BackendConnection;
  // Domain-neutral structural detail (Phase 4) — surfaced in the detail pane.
  // "" when the backend didn't supply them.
  neutralInput: string;
  neutralOutput: string;
  systemDynamics: string;
  structuralPrinciple: string;
  // Per-leg scores for a "technical detail" disclosure (Technical Collaborator
  // audience). scoreRerank is null unless the reranker ran.
  scoreP2: number;
  scoreP3: number;
  scoreCausal: number;
  scoreRerank: number | null;
  // pass_1 grounding surfaces (2026-07-10, professor feedback §3/§5/§7). All ""
  // when the backend didn't supply them, so the UI renders nothing rather than
  // inventing copy.
  methods: string;
  finding: string;         // the paper's single most important stated finding
  sourceSpan: string;      // verbatim abstract sentence the finding came from
  findingConfidence: string; // "HIGH" | "LOW" | "" — model's own confidence
  lexicalMatch: string;    // "title_exact"|"title_fts"|"doi"|"" — §2 exact-match pin
  // §8/§11/§12: venue / author / open-access metadata. Empty/null when unknown.
  authors: string[];
  journal: string;
  publisher: string;
  venueCitedness: number | null;
  isOa: boolean | null;
  oaStatus: string;
  oaUrl: string;
  // Payload for the lazy POST /explain call fired when this card is opened.
  // Optional only because dev-mock results omit it (they carry a baked-in
  // connection and never hit the network). (2026-07-14 lazy-explain.)
  explainSource?: ExplainSource;
}

// Map one backend paper onto the UI's Result shape.
//
// NOTE — fields the backend does not yet provide, approximated here:
//   * crossDomain : true when a paper's domain differs from the top hit's domain
//                   (used as the query's "home" domain). Heuristic, not a real flag.
//   * cite        : INGEST GAP — the papers table itself has no author/journal
//                   columns (ingest.py insert_papers stores only paper_id,
//                   title, abstract, domain, doi, year, source). OpenAlex
//                   exposes authorships + host_venue; until ingest pulls them,
//                   this stays blank and the UI hides the empty rows. Fixing it
//                   requires an ingest + schema change, not a server.py select.
function adaptPaper(p: BackendPaper, homeDomain: string, index: number): Result {
  const mechanism =
    p.mechanism_types && p.mechanism_types.length
      ? p.mechanism_types
      : p.mechanism_family
        ? [p.mechanism_family]
        : [];

  const p2 = p.score_p2 ?? 0;
  const p3 = p.score_p3 ?? 0;

  const idNum = Number(p.paper_id);

  return {
    id: Number.isFinite(idNum) ? idNum : index,
    field: p.domain ?? "",
    crossDomain: !!homeDomain && (p.domain ?? "") !== homeDomain,
    score: p.score ?? 0,
    year: p.year ?? 0,
    title: p.title ?? "Untitled",
    abstract: p.abstract ?? "",
    plain: p.causal_summary || p.canonical_sentence || "",
    cite: "", // TODO(backend): no author/journal metadata available yet
    mechanism,
    url: p.doi ? `https://doi.org/${p.doi}` : "#",
    whyMatched:
      p.structural_principle || p.causal_summary || p.canonical_sentence_p3 || "",
    // Real grounded reasoning from the backend (explain=true). Defaults to {}
    // so consumers can safely check `Object.keys(connection).length`.
    connection: p.connection ?? {},
    // Domain-neutral structural detail + per-leg scores (Phase 4).
    neutralInput: p.domain_neutral_input ?? "",
    neutralOutput: p.domain_neutral_output ?? "",
    systemDynamics: p.system_dynamics ?? "",
    structuralPrinciple: p.structural_principle ?? "",
    scoreP2: p2,
    scoreP3: p3,
    scoreCausal: p.score_causal ?? 0,
    scoreRerank: p.score_rerank ?? null,
    methods: p.methods ?? "",
    finding: p.results ?? "",
    sourceSpan: p.source_span ?? "",
    findingConfidence: (p.results_confidence ?? "").toUpperCase(),
    lexicalMatch: p.lexical_match ?? "",
    authors: Array.isArray(p.authors) ? p.authors : [],
    journal: p.journal ?? "",
    publisher: p.publisher ?? "",
    venueCitedness: typeof p.venue_citedness === "number" ? p.venue_citedness : null,
    isOa: typeof p.is_oa === "boolean" ? p.is_oa : null,
    oaStatus: p.oa_status ?? "",
    oaUrl: p.oa_url ?? "",
    explainSource: {
      paper_id: p.paper_id,
      score: p.score ?? 0,
      title: p.title ?? "",
      domain: p.domain ?? "",
      abstract: p.abstract ?? "",
      methods: p.methods ?? "",
      results: p.results ?? "",
      causal_summary: p.causal_summary ?? "",
      mechanism_family: p.mechanism_family ?? "",
      structural_principle: p.structural_principle ?? "",
      domain_neutral_input: p.domain_neutral_input ?? "",
      domain_neutral_output: p.domain_neutral_output ?? "",
    },
  };
}

// Retrieval mode (2026-06-13). Picks which backend endpoint to hit:
//   "fused" → /query      (P2 + P3 fused; the default, full pipeline)
//   "p2"    → /query_p2    (topical/semantic similarity only)
//   "p3"    → /query_p3    (structural/mechanism similarity only)
// NOTE: until the deployed backend is updated, /query_p2 and /query_p3 ignore
// `explain` and don't return qnorm_phrase — so in those modes the detail panel
// shows its honest fallback and the interpretation line is hidden. Sending
// explain=true to them is harmless (the field is accepted and ignored).
export type RetrievalMode = "fused" | "p2" | "p3";

const MODE_ENDPOINT: Record<RetrievalMode, string> = {
  fused: "/query",
  p2: "/query_p2",
  p3: "/query_p3",
};

// Options for searchPapers.
//   topK    — number of results to request (backend caps at 50).
//   explain — request the grounded 4-layer connection per result. NOTE: the
//             backend explains every paper scoring >= 0.40 at ~1s each
//             (server.py explain_results), so this materially increases query
//             latency. Worth it for the demo's truthfulness; revisit as a lazy
//             per-card fetch if first-paint latency becomes a problem.
//   rewrite — rewrite negation/counterfactual queries before embedding.
//   mode    — which retrieval endpoint to use (default "fused").
export interface SearchOptions {
  topK?: number;
  explain?: boolean;
  rewrite?: boolean;
  mode?: RetrievalMode;
  // Ontology re-route (2026-06-16). When set to a mechanism family key, the
  // backend pins the P3 leg to that family's neutral phrase instead of
  // classifying — so the user can re-run under their own label, live. Only
  // honored by the fused /query endpoint.
  forceFamily?: string;
}

// Query the backend and return adapted results + a query interpretation.
// Returns empty results (not a throw) on any network/HTTP error so the UI
// degrades gracefully (it shows an empty-results state rather than crashing).
export async function searchPapers(
  query: string,
  accessToken?: string,
  opts: SearchOptions = {},
): Promise<SearchResponse> {
  const { topK = 20, explain = false, rewrite = false, mode = "fused", forceFamily } = opts;
  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    // When the backend has auth enabled, it requires this bearer token.
    if (accessToken) headers["Authorization"] = `Bearer ${accessToken}`;

    const endpoint = MODE_ENDPOINT[mode];
    const body: Record<string, unknown> = { query, top_k: topK, explain, rewrite };
    // force_family only affects the fused endpoint's qnorm; harmless elsewhere.
    if (forceFamily) body.force_family = forceFamily;
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      console.error(`Backend ${endpoint} failed: ${res.status} ${res.statusText}`);
      return { results: [], interpretation: null, family: null, familyForced: false, termExpansions: [] };
    }

    const data: BackendQueryResponse = await res.json();
    const papers = data.results ?? [];
    // The top-ranked result's domain is treated as the query's "home" domain;
    // every other domain counts as cross-domain.
    const homeDomain = papers[0]?.domain ?? "";
    const interpretation =
      typeof data.scoring?.qnorm_phrase === "string" ? data.scoring.qnorm_phrase : null;
    const family =
      typeof data.scoring?.qnorm_family === "string" ? data.scoring.qnorm_family : null;
    const familyForced = data.scoring?.qnorm_forced === true;
    const termExpansions = Array.isArray(data.scoring?.term_expansions)
      ? (data.scoring!.term_expansions as TermExpansion[])
      : [];

    const mapped = papers.map((p, i) => adaptPaper(p, homeDomain, i));

    return { results: mapped, interpretation, family, familyForced, termExpansions };
  } catch (err) {
    console.error("Backend /query request errored:", err);
    return { results: [], interpretation: null, family: null, familyForced: false, termExpansions: [] };
  }
}

// Fetch the grounded 4-layer connection for a SINGLE already-retrieved paper
// (lazy detail-panel fill; the list is fetched with explain=false). Returns {}
// on any network/HTTP error or below the backend's 0.40 floor, so the caller
// renders the honest fallback rather than throwing. (2026-07-14 lazy-explain.)
export async function explainPaper(
  query: string,
  source: ExplainSource,
  accessToken?: string,
): Promise<BackendConnection> {
  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (accessToken) headers["Authorization"] = `Bearer ${accessToken}`;
    const res = await fetch(`${API_BASE}/explain`, {
      method: "POST",
      headers,
      body: JSON.stringify({ query, paper: source }),
    });
    if (!res.ok) return {};
    const data = await res.json();
    return (data.connection ?? {}) as BackendConnection;
  } catch (err) {
    console.error("Backend /explain request errored:", err);
    return {};
  }
}
