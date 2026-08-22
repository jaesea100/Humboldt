"use client";

// ---------------------------------------------------------------------------
// /app — the Puzzle search view.
//
// VERSION LOG
//   2026-06-13  Phase 1 (truthfulness — see APP_VIEW_AUDIT.md Part 4):
//               - fetchResults now requests explain=true so results carry the
//                 backend's real 4-layer `connection`.
//               - Detail panel "Why It Matches" / "Cross-Domain Bridge" no
//                 longer use hardcoded copy; they render shared_class /
//                 mechanism_paper / boundary / hypothesis, with an honest
//                 fallback when the backend abstains.
//               - Result-card mechanism labels no longer rendered as code with
//                 underscores; shown as plain chips (.analogyMechChip).
//   2026-06-13  Phase 2 (plain-language presentation — APP_VIEW_AUDIT.md P4):
//               - All mechanism labels routed through mechanismLabel() so the
//                 10 internal families show their plain names + tooltips
//                 (cards, "Matching on" chips, detail tags, cluster card).
//               - Raw "SIM 0.46" card badge replaced with a Strong/Good/
//                 Moderate/Weak strength indicator (exact number stays in the
//                 detail pane). "SURP 0.81" replaced with a plain
//                 "Unexpectedness" band. See lib/mechanisms.ts.
//   2026-06-13  Phase 3 (filters — APP_VIEW_AUDIT.md P4):
//               - Added a match-strength FLOOR filter (Show all / Strong /
//                 Good / Moderate) and a mechanism/"Pattern" filter (plain
//                 labels + tooltips + counts) that actually narrow the list.
//               - Added counts to the Field dropdown.
//               - Added a persistent active-filters strip with per-chip clear
//                 and a Clear all. State: strengthFloor, activeMechs.
//   2026-06-13  Phase 4 (rich fields, robustness, polish — APP_VIEW_AUDIT P4):
//               - Detail pane now surfaces the dropped domain-neutral fields
//                 (input→output, system_dynamics, structural_principle) and a
//                 collapsed "Technical detail" with per-leg scores.
//               - "Puzzle read your query as …" interpretation line (qnorm_phrase).
//               - FIELD_DISTANCE hardcode replaced with a data-driven distance.
//               - Domain color dots (lib/domains.ts) on cards + detail.
//               - Always-blank Author/Source rows hidden (ingest gap documented).
//   2026-06-13  Polish (post-live-test): removed remaining underscore leaks —
//               domain names now humanized for display via domainLabel()
//               (card meta, detail Field, Field Bridge, field filter/strip);
//               structural_principle / system_dynamics / whyMatched routed
//               through humanizeLabel() so tokens like "threshold_gating" read
//               as "Threshold gating". Display-only; raw keys kept for logic.
//   2026-06-13  Removed Surprise/Unexpectedness (degenerate — see mechanisms.ts).
//               Added a Retrieval mode switch (Fused / Topical P2 / Structural
//               P3) that re-runs the query against /query, /query_p2, /query_p3.
//   2026-06-13  Surfaced the Retrieval mode + a new Result-count (top_k:
//               10/20/30/50) control on the EMPTY screen too, so both are
//               choosable before the first search (not only after). On the empty
//               screen they set the preference; on the results screen they
//               re-run. top_k is now user-controlled (was hardcoded 20).
//   2026-06-18  Security: searching now requires sign-in. runSearch() prompts the
//               login gate when there's no session instead of firing a request the
//               backend (PUZZLE_REQUIRE_AUTH=on) would 401. See
//               SECURITY_AUDIT_AND_PROMPT.md.
//   2026-06-18  Home redesign (sidebar + prompt area):
//               - Replaced the history-only `prevSidebar` with a persistent
//                 Gemini/Claude-style rail (`homeSidebar`) in Humboldt's design
//                 language: serif wordmark, New-search, recent history, and the
//                 ACCOUNT / sign-in block pinned to the BOTTOM, with expand/
//                 collapse (64px icon rail ↔ 280px). Sign-in/out moved off the
//                 top header into the sidebar; the header is now hidden on the
//                 empty screen (sidebar is the chrome there).
//               - Fixed cropping of the Retrieval/Results controls + suggestion
//                 pills: the prompt block (`emptyGroup`) is now height-capped with
//                 an internal scroll fallback, the controls are grouped, and the
//                 suggestion label is one line. See page.module.css 2026-06-18.
//   2026-06-15  Phase 5 (clearer connections, less jargon — professor-facing):
//               - Detail "Why It Matches" replaced by a "How they connect"
//                 narrative chain that now SURFACES the query-side mechanism
//                 (connection.mechanism_query) the old UI dropped: your
//                 question's mechanism → this paper's mechanism → shared
//                 structure (emphasized), then boundary + a highlighted testable
//                 prediction. New CSS: .connChain/.connStep*/.detailHypothesis.
//               - Terminology cleanup: "Puzzle read your query as" →
//                 "Interpreted your query as" (Puzzle is the internal codename);
//                 dropped "P2"/"P3" codes from the Technical-detail leg labels
//                 and the Topical/Structural mode tooltips; "Structural
//                 translation" → "The underlying pattern".
//               - Results-list Analogy Bridge card: its one-line "why" now
//                 prefers the grounded shared-structure sentence
//                 (connection.shared_class) instead of the raw structural_principle
//                 engine field, matching the detail panel; humanized fallback kept.
// ---------------------------------------------------------------------------

import React, { useState, useRef, useCallback, useEffect } from "react";
import HCanvas from "@/components/Hero/HCanvas";
import GraphView from "./GraphView";
import { searchPapers, explainPaper, type BackendConnection, type ExplainSource, type RetrievalMode, type TermExpansion } from "@/lib/api";
import { DEV_BYPASS, mockSearch } from "@/lib/devMock";
import { IconChevronDown, IconCheck, IconX, IconArrowRight, IconMore, IconFlag } from "./icons";
import { toRis, toBibtex, downloadText, type Citable } from "@/lib/citations";
import {
  mechanismLabel, mechanismTooltip, humanizeLabel,
  strengthOf, STRENGTH_TOOLTIP,
  ALL_FAMILIES, FAMILY_DEPTH, familyDepth, assessCrossDomainConfidence,
} from "@/lib/mechanisms";
import { submitFeedback, getFeedback, type FeedbackKind } from "@/lib/feedback";
import { domainColor, domainLabel } from "@/lib/domains";
import { useAuth, firstNameOf } from "@/lib/useAuth";
import { loadHistory, addHistory } from "@/lib/history";
import { supabase } from "@/lib/supabase";
import LoginGate from "@/components/Auth/LoginGate";
import styles from "./page.module.css";

// Connected to the Puzzle backend (FastAPI /query). searchPapers() in lib/api.ts
// calls the backend and adapts its response to the Result shape below. The
// access token is forwarded so the backend can authenticate the request.
//
// explain:true asks the backend for the grounded 4-layer `connection` per
// result (mechanism → shared class → boundary → hypothesis). This is what the
// detail panel renders instead of the previously hardcoded copy. It adds query
// latency (~1s per result >= 0.40); see SearchOptions in lib/api.ts.
async function fetchResults(
  query: string, token?: string, mode: RetrievalMode = "fused", forceFamily?: string,
) {
  // LOCAL-ONLY dev bypass (lib/devMock.ts): serve crafted fixtures instead of the
  // backend so the results UI can be verified without a login/backend. Inert in
  // production (NODE_ENV guard + git-ignored flag).
  if (DEV_BYPASS) return mockSearch(query, mode, RESULT_COUNT);
  // explain=false: the list no longer waits on per-paper LLM calls. The grounded
  // connection is fetched lazily on card-open via explainPaper. (2026-07-14)
  return searchPapers(query, token, { explain: false, mode, topK: RESULT_COUNT, forceFamily });
}

const SUGGESTIONS = [
  "Trophic cascade propagation in food webs",
  "Synchronization in coupled oscillator networks",
  "Information bottleneck in neural coding",
  "Phase transitions in complex adaptive systems",
];

// Search history now lives in Supabase (per-user). loadHistory / addHistory are
// imported from @/lib/history; SearchHistoryEntry mirrors that row shape.
interface SearchHistoryEntry {
  id: string;
  query: string;
  timestamp: number;
}

function relativeTime(ts: number): string {
  const diff = Math.floor((Date.now() - ts) / 1000);
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

function parseCite(cite: string): { authors: string; journal: string } {
  const m = cite.match(/\(\d{4}\)\.\s*/);
  if (!m) return { authors: cite, journal: "" };
  const authors = cite.slice(0, cite.indexOf(m[0])).trim().replace(/\.$/, "");
  const after = cite.slice(cite.indexOf(m[0]) + m[0].length).trim();
  const commaIdx = after.indexOf(",");
  const journal = commaIdx > -1 ? after.slice(0, commaIdx).trim() : after.replace(/\.$/, "");
  return { authors, journal };
}

// §11: render a real author list compactly — full list up to 3, then "et al.".
function formatAuthors(authors: string[]): string {
  if (authors.length <= 3) return authors.join(", ");
  return `${authors.slice(0, 3).join(", ")}, et al. (${authors.length})`;
}

// NOTE (Phase 4): the old hardcoded FIELD_DISTANCE map (Biology=0, Physics=1, …)
// was removed — it sent any corpus domain outside those six to a 99 tie. Field
// distance is now computed per query from the data; see fieldDistanceMap below.

// Match-strength FLOOR options (Phase 3). A floor, not a band: picking "good"
// shows everything Good or better. Cutoffs match strengthOf() / the bands in
// RESULTS_PRESENTATION.md Part 1. UI_UX_GUIDELINES.md Part 2 specifies this
// filter and warns to keep the floor low so cross-domain hits aren't lost.
type StrengthFloor = "all" | "moderate" | "good" | "strong";
const STRENGTH_FLOOR: Record<StrengthFloor, number> = {
  all: 0, moderate: 0.44, good: 0.55, strong: 0.75,
};
const STRENGTH_FLOOR_OPTS: { key: StrengthFloor; label: string }[] = [
  { key: "all", label: "Show all" },
  { key: "strong", label: "Strong only" },
  { key: "good", label: "Good & up" },
  { key: "moderate", label: "Moderate & up" },
];

// Retrieval mode segmented control (2026-06-13). Lets the user run the same
// query three ways — fused (full pipeline), topical-only (P2), structural-only
// (P3) — to compare what each leg surfaces. Hits /query, /query_p2, /query_p3.
const MODE_OPTS: { key: RetrievalMode; label: string; tip: string }[] = [
  { key: "fused", label: "Fused", tip: "Topical + structural similarity combined (the full search)." },
  { key: "p2", label: "Topical", tip: "Topical similarity only — papers about similar things." },
  { key: "p3", label: "Structural", tip: "Structural similarity only — papers with the same underlying mechanism." },
];

// Fixed result count (2026-07-14): the count selector was removed — the list
// now loads fast (explain=false) and weak matches collapse behind a divider, so
// the knob stopped mattering. Backend caps at 50; 15 is well under.
const RESULT_COUNT = 15;

// Cache key for a (mode, family) result under the CURRENT query. Lets a
// mode/reroute switch reuse an already-fetched response instantly. (2026-07-12)
const cacheKey = (mode: RetrievalMode, family: string | null) =>
  `${mode}|${family ?? "auto"}`;

type AppState = "empty" | "loading" | "results";

interface Result {
  id: number; field: string; crossDomain: boolean; score: number; year: number;
  title: string; abstract: string; plain: string; cite: string; mechanism: string[]; url: string;
  whyMatched: string;
  // Backend's real grounded explanation (explain=true). {} when unavailable.
  connection: BackendConnection;
  // Phase 4: domain-neutral structural detail + per-leg scores (detail pane).
  neutralInput: string; neutralOutput: string; systemDynamics: string; structuralPrinciple: string;
  scoreP2: number; scoreP3: number; scoreCausal: number; scoreRerank: number | null;
  // pass_1 grounding surfaces (2026-07-10, professor feedback §3/§5/§7). "" when absent.
  methods: string; finding: string; sourceSpan: string; findingConfidence: string;
  // §2: set when pinned by the exact-title / DOI lexical short-circuit. "" otherwise.
  lexicalMatch: string;
  // §8/§11/§12: venue / author / open-access metadata.
  authors: string[]; journal: string; publisher: string;
  venueCitedness: number | null; isOa: boolean | null; oaStatus: string; oaUrl: string;
  // Payload for the lazy POST /explain call fired when this card is opened.
  // Optional only because dev-mock results omit it (they carry a baked-in
  // connection and never hit the network). (2026-07-14 lazy-explain.)
  explainSource?: ExplainSource;
}

export default function AppPage() {
  const { session, user, loading: authLoading } = useAuth();
  const firstName = firstNameOf(user);
  const greetingText = firstName ? `Welcome back,\n${firstName}.` : "Welcome.";
  const [showLogin, setShowLogin]             = useState(false);
  const [appState, setAppState]               = useState<AppState>("empty");
  const [query, setQuery]                     = useState("");
  const [inputValue, setInputValue]           = useState("");
  const [activeResult, setActiveResult]       = useState<Result | null>(null);
  const [results, setResults]                 = useState<Result[]>([]);
  const [activeFilters, setActiveFilters]     = useState<Set<string>>(new Set());
  const [crossDomainOnly, setCrossDomainOnly] = useState(false);
  // Phase 3 filters. strengthFloor = minimum match strength to show.
  // activeMechs = mechanism labels currently included (default: all present).
  const [strengthFloor, setStrengthFloor]     = useState<StrengthFloor>("all");
  const [activeMechs, setActiveMechs]         = useState<Set<string>>(new Set());
  // Phase 4: plain-language interpretation of the query (qnorm_phrase). null
  // when the backend's classifier abstained.
  const [interpretation, setInterpretation]   = useState<string | null>(null);
  // §1 (2026-07-10): scientific abbreviations the backend expanded before
  // embedding (e.g. Q → blood flow), shown so the expert can confirm the parse.
  const [termExpansions, setTermExpansions]   = useState<TermExpansion[]>([]);
  // The mechanism family the query routed into (key), and whether the user
  // pinned it via the live re-route control. (2026-06-16)
  const [routedFamily, setRoutedFamily]       = useState<string | null>(null);
  const [familyForced, setFamilyForced]       = useState<boolean>(false);
  // Currently-pinned family for re-routing (null = auto-classify). Preserved
  // across mode/count re-runs; reset on a fresh typed query.
  const [forcedFamily, setForcedFamily]       = useState<string | null>(null);
  const [rerouteOpen, setRerouteOpen]         = useState(false);
  // Right-column tab: the Insights dashboard or the Obsidian-style Graph. (2026-06-16)
  const [rightTab, setRightTab]               = useState<"insights" | "graph">("insights");
  // Per-result feedback flag for the open detail panel (mirrors localStorage).
  const [activeFeedback, setActiveFeedback]   = useState<FeedbackKind | null>(null);
  // Detail-panel redesign (2026-07-11): abstract collapses by default (the
  // grounded quote above it already surfaces the key sentence); reset per-paper
  // in the same effect that resets activeFeedback below.
  const [abstractExpanded, setAbstractExpanded] = useState(false);
  // Per-card feedback overrides (so the inline card flag re-renders without a
  // localStorage re-read). Undefined for a card = fall back to getFeedback().
  const [cardFlags, setCardFlags]             = useState<Record<number, FeedbackKind | null>>({});
  // Retrieval mode (2026-06-13): fused | p2 | p3.
  const [mode, setMode]                       = useState<RetrievalMode>("fused");
  // 2026-07-12: per-query result cache — flipping mode/family is instant and
  // skips the full-screen "Thinking" loader. Key `${mode}|${family}`; only
  // successful non-empty responses are stored; cleared on a fresh typed query.
  const modeCache = useRef<Map<string, Awaited<ReturnType<typeof fetchResults>>>>(new Map());
  // True during a cache-MISS re-run so the results list shows skeletons while the
  // new lens loads (no full-screen loader).
  const [switching, setSwitching]             = useState(false);
  // Latest-wins guard (2026-07-12): every fetch (fresh search or lens/count/reroute
  // switch) takes a sequence number; a response is applied only if it's still the
  // latest. Stops a slow in-flight switch from clobbering a newer selection and
  // stops the skeleton from sticking when you switch back mid-load.
  const reqSeq = useRef(0);
  // Which lenses are fetching (cache miss OR background prefetch), for per-tab
  // spinners. A set — Topical and Structural can both prefetch at once while the
  // user sits on Fused. (2026-07-14: was a single loadingMode.)
  const [loadingModes, setLoadingModes]       = useState<Set<RetrievalMode>>(new Set());
  const addLoading = (m: RetrievalMode) =>
    setLoadingModes(prev => { const n = new Set(prev); n.add(m); return n; });
  const removeLoading = (m: RetrievalMode) =>
    setLoadingModes(prev => { const n = new Set(prev); n.delete(m); return n; });
  // Lazy per-card explanations (2026-07-14). The list is fetched explain=false;
  // the grounded connection is fetched on card-open. Cache is keyed by
  // `${query}::${id}` — the connection depends only on query + paper, so it is
  // shared across lenses (fused/topical/structural) and survives tab switches.
  const explainCache = useRef<Map<string, BackendConnection>>(new Map());
  const explainSeq = useRef(0);
  const [activeConnection, setActiveConnection] = useState<BackendConnection>({});
  const [explainLoading, setExplainLoading]     = useState(false);
  // When the detail panel closes (activeResult → null), drop the stale
  // connection so a reopen starts clean. (2026-07-14 lazy-explain.)
  useEffect(() => {
    if (!activeResult) { setActiveConnection({}); setExplainLoading(false); }
  }, [activeResult]);
  // 2026-07-12 (UX overhaul §D): weak matches are collapsed behind a divider so a
  // list is led by strong/moderate hits instead of padded with weak filler.
  const [showWeak, setShowWeak]               = useState(false);
  const [searchFocused, setSearchFocused]     = useState(false);
  const [prevSidebarCollapsed, setPrevSidebarCollapsed] = useState(false);
  // 2026-06-18: ref to the home search input so the sidebar's "New search"
  // button can clear and re-focus it.
  const emptySearchRef = useRef<HTMLInputElement | null>(null);
  const [hiddenCards, setHiddenCards]         = useState<Set<string>>(new Set());
  const [lastDismissed, setLastDismissed]     = useState<string | null>(null);
  const undoTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Anchor for the "check against the abstract" jump in the detail panel.
  const abstractRef = useRef<HTMLDivElement | null>(null);
  const scrollToAbstract = () =>
    abstractRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  const [openDropdown, setOpenDropdown]       = useState<string | null>(null);
  const [sortMode, setSortMode]               = useState<"score" | "year-asc" | "year-desc" | "field-dist">("score");
  const [exportOpen, setExportOpen]           = useState(false);   // §11: RIS/BibTeX export menu
  const [compareIds, setCompareIds]           = useState<Set<number>>(new Set());  // §14a
  const [showCompare, setShowCompare]         = useState(false);   // §14a: comparison modal open
  const [yearExpanded, setYearExpanded]       = useState(false);
  const [cardOrder, setCardOrder]             = useState(["year", "crossdomain", "bridge", "cluster"]);
  const [searchHistory, setSearchHistory]     = useState<SearchHistoryEntry[]>([]);
  const [draggingId, setDraggingId]           = useState<string | null>(null);
  const [dragOverId, setDragOverId]           = useState<string | null>(null);
  const dragCard                              = useRef<string | null>(null);
  const hideCard = (id: string) => {
    setHiddenCards(prev => { const next = new Set(prev); next.add(id); return next; });
    setLastDismissed(id);
    if (undoTimerRef.current) clearTimeout(undoTimerRef.current);
    undoTimerRef.current = setTimeout(() => setLastDismissed(null), 4000);
  };

  const undoDismiss = () => {
    if (!lastDismissed) return;
    setHiddenCards(prev => { const next = new Set(prev); next.delete(lastDismissed); return next; });
    setLastDismissed(null);
    if (undoTimerRef.current) clearTimeout(undoTimerRef.current);
  };

  const handleCardDragStart = (e: React.DragEvent<HTMLDivElement>, id: string) => {
    dragCard.current = id;
    setDraggingId(id);
    e.dataTransfer.effectAllowed = "move";
  };

  const handleCardDragEnd = () => {
    setDraggingId(null);
    setDragOverId(null);
    dragCard.current = null;
  };

  const handleCardDragOver = (e: React.DragEvent<HTMLDivElement>, id: string) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
    if (dragOverId !== id) setDragOverId(id);
  };

  const handleCardDrop = (e: React.DragEvent<HTMLDivElement>, toId: string) => {
    e.preventDefault();
    const fromId = dragCard.current;
    if (!fromId || fromId === toId) return;
    setCardOrder(prev => {
      const next = [...prev];
      const fi = next.indexOf(fromId);
      const ti = next.indexOf(toId);
      if (fi === -1 || ti === -1) return prev;
      next.splice(fi, 1);
      next.splice(ti, 0, fromId);
      return next;
    });
    setDraggingId(null);
    setDragOverId(null);
    dragCard.current = null;
  };

  useEffect(() => {
    try {
      const co = localStorage.getItem("humboldt_card_order");
      if (co) setCardOrder(JSON.parse(co));
      const hc = localStorage.getItem("humboldt_hidden_cards");
      if (hc) setHiddenCards(new Set(JSON.parse(hc)));
    } catch {}
  }, []);

  // Load this user's saved searches from Supabase once authenticated.
  useEffect(() => {
    if (!user) { setSearchHistory([]); return; }
    loadHistory().then(setSearchHistory);
  }, [user]);

  // Close the sign-in modal once a session is established.
  useEffect(() => {
    if (session) setShowLogin(false);
  }, [session]);

  useEffect(() => {
    try { localStorage.setItem("humboldt_card_order", JSON.stringify(cardOrder)); } catch {}
  }, [cardOrder]);

  useEffect(() => {
    try { localStorage.setItem("humboldt_hidden_cards", JSON.stringify(Array.from(hiddenCards))); } catch {}
  }, [hiddenCards]);

  const loadTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // `searchMode` / `searchTopK` let callers (the mode + count switches) run with
  // values that may differ from current state, since setState is async.
  // Push a backend response into the UI. `preservePlace` is true for a
  // mode/count/reroute switch — keep the open paper (if it's still in this mode)
  // and the display prefs; false for a fresh query, which resets both. (2026-07-12)
  const applyResult = (data: Awaited<ReturnType<typeof fetchResults>>, preservePlace: boolean) => {
    setShowWeak(false);   // each new result set re-collapses weak matches (§D)
    setResults(data.results);
    setInterpretation(data.interpretation);
    setRoutedFamily(data.family);
    setFamilyForced(data.familyForced);
    setTermExpansions(data.termExpansions);
    setActiveFilters(new Set(data.results.map(r => r.field)));
    // Start with every mechanism present selected (no narrowing). Phase 3.
    setActiveMechs(new Set(data.results.flatMap(r => r.mechanism)));
    if (preservePlace) {
      // Keep the open paper selected if it still appears in this mode — swap to
      // the new object so per-leg scores refresh; otherwise close the panel.
      setActiveResult(prev => (prev ? data.results.find(r => r.id === prev.id) ?? null : null));
    } else {
      setStrengthFloor("all");
      setActiveResult(null);
    }
  };

  // A FRESH typed query (search box, suggestion pill, history). Clears the
  // per-query cache, shows the full-screen loader, fetches, caches, records history.
  const runSearch = useCallback(async (
    q: string, searchMode: RetrievalMode = "fused", forceFamily?: string,
  ) => {
    if (!q.trim()) return;
    // 2026-06-18 (security): the backend now requires a valid Supabase token
    // (PUZZLE_REQUIRE_AUTH=on) so the paid /query endpoints aren't open. Rather
    // than fire a request that would 401 and render an empty result set, prompt
    // sign-in. See SECURITY_AUDIT_AND_PROMPT.md.
    if (!session) { setShowLogin(true); return; }
    const seq = ++reqSeq.current;         // newest request — supersedes any pending switch
    modeCache.current.clear();            // a new query makes the prior modes stale
    explainCache.current.clear();   // explanations are per-query; drop the old set
    setSwitching(false);
    setLoadingModes(new Set());
    setQuery(q);
    setInputValue(q);
    setMode(searchMode);
    // forceFamily === undefined => a fresh query, reset to auto routing.
    setForcedFamily(forceFamily ?? null);
    setRerouteOpen(false);
    setAppState("loading");
    setActiveResult(null);
    const data = await fetchResults(q, session?.access_token, searchMode, forceFamily);
    if (seq !== reqSeq.current) return;   // a newer search/switch started — discard
    if (data.results.length) {
      modeCache.current.set(cacheKey(searchMode, forceFamily ?? null), data);
    }
    applyResult(data, false);
    setAppState("results");
    // Warm the other lenses + top-3 explanations in the background (latest-wins
    // via `seq`). Switching tabs and opening top cards is then instant.
    prefetchLenses(q, searchMode, forceFamily ?? null, seq);
    prewarmExplanations(data.results, q, seq);
    // Persist to this user's history, then refresh the sidebar list.
    if (user) {
      addHistory(user.id, q).then(() => loadHistory().then(setSearchHistory));
    }
  }, [session, user]);

  // Re-run the CURRENT query under a different mode / count / family WITHOUT the
  // full-screen loader. Cache hit → swap in instantly; miss → keep the current
  // results on screen with an inline switcher spinner, fetch once, then cache.
  const switchTo = async (
    nextMode: RetrievalMode, nextFamily: string | null,
  ) => {
    if (!query.trim()) return;
    if (!session) { setShowLogin(true); return; }
    const seq = ++reqSeq.current;         // this click is now the latest request
    // Reflect the new selection in the controls immediately.
    setMode(nextMode);
    setForcedFamily(nextFamily);
    const key = cacheKey(nextMode, nextFamily);
    const cached = modeCache.current.get(key);
    if (cached) {
      // Already loaded → swap in instantly and clear any leftover loading state,
      // so switching back mid-load never leaves the skeleton stuck.
      applyResult(cached, true);
      setSwitching(false);
      removeLoading(nextMode);
      return;
    }
    setSwitching(true);
    addLoading(nextMode);
    const data = await fetchResults(query, session?.access_token, nextMode, nextFamily ?? undefined);
    if (seq !== reqSeq.current) { removeLoading(nextMode); return; }   // superseded — clear this tab's spinner and discard
    if (data.results.length) modeCache.current.set(key, data);
    applyResult(data, true);
    setSwitching(false);
    removeLoading(nextMode);
  };

  // Switch retrieval mode. On the results screen, re-run the current query in that
  // mode (cache-backed); on the empty screen, just remember the choice.
  const changeMode = (next: RetrievalMode) => {
    if (next === mode) return;
    if (appState === "results" && query.trim()) switchTo(next, forcedFamily);
    else setMode(next);
  };

  // Live ontology re-route: re-run the same query pinned to a chosen mechanism
  // family (or back to auto with null). Only meaningful in fused mode, where
  // qnorm runs. (2026-06-16)
  const rerouteTo = (familyKey: string | null) => {
    setRerouteOpen(false);
    if (!query.trim()) return;
    switchTo("fused", familyKey);
  };

  // Record a feedback flag for the open result; reflect the toggled state in
  // both the detail panel and the matching card.
  const flagActive = async (kind: FeedbackKind) => {
    if (!activeResult) return;
    const next = await submitFeedback({
      resultId: activeResult.id, query, family: routedFamily, kind, forced: familyForced,
    });
    setActiveFeedback(next);
    setCardFlags(prev => ({ ...prev, [activeResult.id]: next }));
  };

  // Low-friction inline flag from a result card (no need to open the panel).
  // stopPropagation so the click doesn't also open/close the detail view.
  const flagCard = async (e: React.MouseEvent, r: Result, kind: FeedbackKind) => {
    e.stopPropagation();
    const next = await submitFeedback({
      resultId: r.id, query, family: routedFamily, kind, forced: familyForced,
    });
    setCardFlags(prev => ({ ...prev, [r.id]: next }));
    if (activeResult?.id === r.id) setActiveFeedback(next);
  };

  // Current flag state for a card: an explicit override wins, else localStorage.
  const cardFlagOf = (r: Result): FeedbackKind | null =>
    r.id in cardFlags ? cardFlags[r.id] : getFeedback(r.id, query);

  // Open a result card and lazily fill its grounded connection. Cache hit →
  // instant; below the 0.40 floor → honest fallback, no call; miss → detail
  // panel opens immediately with an inline spinner while /explain runs.
  const openResult = (r: Result) => {
    setActiveResult(r);
    const seq = ++explainSeq.current;
    // Dev-mock results carry a baked-in connection and no explainSource.
    if (DEV_BYPASS || !r.explainSource) {
      setActiveConnection(r.connection || {});
      setExplainLoading(false);
      return;
    }
    const key = `${query}::${r.id}`;
    const cached = explainCache.current.get(key);
    if (cached) {
      setActiveConnection(cached);
      setExplainLoading(false);
      return;
    }
    if (r.score < 0.40) {
      setActiveConnection({});
      setExplainLoading(false);
      return;
    }
    setActiveConnection({});
    setExplainLoading(true);
    explainPaper(query, r.explainSource, session?.access_token).then(conn => {
      // Only cache a real connection. explainPaper returns {} on any error
      // (429/network/parse); caching that would pin the card to the fallback
      // with no retry. Below-floor papers never reach here, so {} == error.
      if (Object.keys(conn).length) explainCache.current.set(key, conn);
      if (seq !== explainSeq.current) return;   // a newer open superseded this
      setActiveConnection(conn);
      setExplainLoading(false);
    });
  };

  const ALL_MODES: RetrievalMode[] = ["fused", "p2", "p3"];

  // After a fresh search, warm the OTHER two lenses in the background so
  // switching tabs is instant. Each shows a spinner (loadingModes) until ready.
  // explain=false keeps each ~1s. Guarded by reqSeq: a newer search/switch stops
  // stale prefetches from populating the cache. 429/errors fail silently.
  const prefetchLenses = (
    q: string, currentMode: RetrievalMode, family: string | null, seq: number,
  ) => {
    if (DEV_BYPASS) return;
    ALL_MODES.filter(m => m !== currentMode).forEach(async m => {
      const key = cacheKey(m, family);
      if (modeCache.current.has(key)) return;
      addLoading(m);
      try {
        const d = await fetchResults(q, session?.access_token, m, family ?? undefined);
        if (seq === reqSeq.current && d.results.length) modeCache.current.set(key, d);
      } catch { /* background: fall back to on-demand load */ }
      finally { removeLoading(m); }
    });
  };

  // Pre-warm the top 3 results' grounded connections into explainCache so the
  // first clicks are instant. Kept at 3 to stay under the rate limit. Silent on
  // failure; guarded by reqSeq. (2026-07-14 lazy-explain.)
  const prewarmExplanations = (rs: Result[], q: string, seq: number) => {
    if (DEV_BYPASS) return;
    rs.slice(0, 3).forEach(async r => {
      if (!r.explainSource || r.score < 0.40) return;
      const key = `${q}::${r.id}`;
      if (explainCache.current.has(key)) return;
      try {
        const conn = await explainPaper(q, r.explainSource, session?.access_token);
        // Only cache a real connection — {} means a transient error, not a
        // valid empty answer (below-floor papers are skipped above), so leave
        // the key unset and let the card re-fetch on open.
        if (seq === reqSeq.current && Object.keys(conn).length) explainCache.current.set(key, conn);
      } catch { /* background: fall back to on-demand load */ }
    });
  };

  // Shared button renderers so the mode + count controls look identical on the
  // empty screen (dark) and the results screen (light) — only the class set
  // differs. (2026-06-13)
  const renderModeButtons = (btnCls: string, activeCls: string) =>
    MODE_OPTS.map(m => (
      <button
        key={m.key}
        type="button"
        className={mode === m.key ? `${btnCls} ${activeCls}` : btnCls}
        onClick={() => changeMode(m.key)}
        title={m.tip}
        aria-pressed={mode === m.key}
        aria-busy={loadingModes.has(m.key)}
      >
        {m.label}
        {loadingModes.has(m.key) && <span className={styles.tabSpinner} aria-hidden="true" />}
      </button>
    ));

  // Reflect any existing feedback flag for the newly-opened result, and collapse
  // the abstract again (2026-07-11 redesign) so it doesn't stay expanded from a
  // previously-viewed paper.
  useEffect(() => {
    if (activeResult) setActiveFeedback(getFeedback(activeResult.id, query));
    else setActiveFeedback(null);
    setAbstractExpanded(false);
  }, [activeResult, query]);

  const handleBack = () => {
    if (loadTimerRef.current) clearTimeout(loadTimerRef.current);
    setAppState("empty");
    setActiveResult(null);
  };

  // 2026-06-18: sidebar "New search" — clear the box and re-focus it. (We're
  // already on the empty screen when the sidebar is visible, so this is a reset.)
  const startNewSearch = () => {
    setInputValue("");
    setActiveResult(null);
    setAppState("empty");
    setTimeout(() => emptySearchRef.current?.focus(), 0);
  };

  const toggleFilter = (label: string) => {
    setActiveFilters(prev => {
      const next = new Set(prev);
      if (next.has(label)) next.delete(label); else next.add(label);
      return next;
    });
  };

  const toggleDropdown = (id: string) =>
    setOpenDropdown(prev => (prev === id ? null : id));

  // ── Filter option universes + counts (Phase 3) ──────────────────────────
  // Counts are over the full result set (stable, matches the field list source).
  const allFields = Array.from(new Set(results.map(r => r.field)));
  const allMechs  = Array.from(new Set(results.flatMap(r => r.mechanism)));
  const fieldCount = (f: string) => results.filter(r => r.field === f).length;
  const mechCount  = (m: string) => results.filter(r => r.mechanism.includes(m)).length;

  const toggleMech = (m: string) => {
    setActiveMechs(prev => {
      const next = new Set(prev);
      if (next.has(m)) next.delete(m); else next.add(m);
      return next;
    });
  };

  const clearAllFilters = () => {
    setActiveFilters(new Set(allFields));
    setActiveMechs(new Set(allMechs));
    setStrengthFloor("all");
    setSortMode("score");
    setCrossDomainOnly(false);
    setOpenDropdown(null);
  };

  // Mechanism narrowing is "off" when every present mechanism is selected.
  const mechNarrowed = activeMechs.size < allMechs.length;

  const visibleResults = results.filter(r =>
    activeFilters.has(r.field)
    && (!crossDomainOnly || r.crossDomain)
    && r.score >= STRENGTH_FLOOR[strengthFloor]
    // Mechanism filter: when narrowed, keep results sharing a selected
    // mechanism; results with no mechanism are always kept (don't vanish).
    && (!mechNarrowed || r.mechanism.length === 0 || r.mechanism.some(m => activeMechs.has(m)))
  );

  // Data-driven field distance (Phase 4) — replaces the hardcoded 6-domain
  // FIELD_DISTANCE map, which sent any other corpus domain to a 99 tie. The
  // query's home domain (the one same-domain result) is distance 0; every other
  // field is ranked by its BEST match score (a closer structural match = nearer),
  // so the ordering is meaningful for whatever domains the corpus actually has.
  const fieldDistanceMap = (() => {
    const home = results.find(r => !r.crossDomain)?.field ?? "";
    const m = new Map<string, number>();
    if (home) m.set(home, 0);
    const best = new Map<string, number>();
    results.forEach(r => {
      if (r.field === home) return;
      best.set(r.field, Math.max(best.get(r.field) ?? 0, r.score));
    });
    Array.from(best.entries())
      .sort((a, b) => b[1] - a[1])
      .forEach(([f], i) => m.set(f, i + 1));
    return m;
  })();

  const displayResults = [...visibleResults].sort((a, b) => {
    if (sortMode === "year-desc") return b.year - a.year;
    if (sortMode === "year-asc") return a.year - b.year;
    if (sortMode === "field-dist")
      return (fieldDistanceMap.get(a.field) ?? 999) - (fieldDistanceMap.get(b.field) ?? 999);
    return b.score - a.score;
  });

  // ── Weak-match collapse (§D) ────────────────────────────────────────────
  // Lead with strong/moderate hits; tuck weak ones behind a divider so the list
  // isn't padded with low-confidence filler. If there are no strong/moderate
  // hits at all, show everything (don't collapse the whole list to a divider).
  const strongResults = displayResults.filter(r => r.score >= STRENGTH_FLOOR.moderate);
  const weakResults   = displayResults.filter(r => r.score <  STRENGTH_FLOOR.moderate);
  const collapseWeak  = !showWeak && strongResults.length > 0 && weakResults.length > 0;
  const shownResults  = collapseWeak ? strongResults : displayResults;

  // ── Topical-fit hint (§C) ───────────────────────────────────────────────
  // Fused often buries a topically-perfect answer under weak cross-domain filler
  // (the demyelination case). Detect that pattern — a strong top hit followed by a
  // mostly-weak tail — and nudge toward Topical. A false positive is harmless: the
  // hint is ignorable. Only on Fused, only once results are settled.
  const topicalHint =
    mode === "fused" && !switching && displayResults.length >= 4 &&
    displayResults[0].score >= STRENGTH_FLOOR.good &&
    weakResults.length / displayResults.length >= 0.5;

  // ── Active-filters strip data (Phase 3) ─────────────────────────────────
  const excludedFields = allFields.filter(f => !activeFilters.has(f));
  const excludedMechs  = allMechs.filter(m => !activeMechs.has(m));
  const anyFilterActive =
    excludedFields.length > 0 || excludedMechs.length > 0 || crossDomainOnly || strengthFloor !== "all";

  const crossDomainCount = visibleResults.filter(r => r.crossDomain).length;
  const crossDomainPct = visibleResults.length > 0
    ? Math.round((crossDomainCount / visibleResults.length) * 1000) / 10
    : 0;

  const queryDomain = results.find(r => !r.crossDomain)?.field ?? "";
  const crossDomainFields = Array.from(new Set(visibleResults.filter(r => r.crossDomain).map(r => r.field)));

  // ── Cross-domain confidence (2026-06-16) ────────────────────────────────
  // Assessed over the FULL result set (not the filtered view) so the honesty
  // banner reflects whether a confident bridge exists at all — independent of
  // what the user has filtered down to. Thin corners (hierarchical_load,
  // oscillatory, …) abstain credibly here instead of dressing up a weak match.
  const crossResultsAll = results.filter(r => r.crossDomain);
  const bestCrossScore = crossResultsAll.reduce((m, r) => Math.max(m, r.score), 0);
  const crossDomainsAll = new Set(crossResultsAll.map(r => r.field)).size;
  const confidence = results.length > 0
    ? assessCrossDomainConfidence({
        family: routedFamily,
        crossCount: crossResultsAll.length,
        bestCrossScore,
        crossDomains: crossDomainsAll,
      })
    : null;
  const routedDepth = routedFamily ? familyDepth(routedFamily) : null;
  // All cross-domain fields across full result set — used in bridge so excluded chips stay visible
  const allCrossDomainFields = Array.from(new Set(results.filter(r => r.crossDomain).map(r => r.field)));
  const mechClusters = (() => {
    const counts = new Map<string, number>();
    visibleResults.forEach(r => r.mechanism.forEach(m => counts.set(m, (counts.get(m) || 0) + 1)));
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  })();

  const yearMin = visibleResults.length > 0 ? Math.min(...visibleResults.map(r => r.year)) : 1970;
  const yearMax = visibleResults.length > 0 ? Math.max(...visibleResults.map(r => r.year)) : 2024;

  const yearDecades = (() => {
    if (visibleResults.length === 0) return [] as { label: string; decade: number; count: number }[];
    const minD = Math.floor(yearMin / 10) * 10;
    const maxD = Math.floor(yearMax / 10) * 10;
    const buckets: { label: string; decade: number; count: number }[] = [];
    for (let d = minD; d <= maxD; d += 10) {
      buckets.push({
        label: `'${String(d).slice(2)}`,
        decade: d,
        count: visibleResults.filter(r => r.year >= d && r.year < d + 10).length,
      });
    }
    return buckets;
  })();
  const maxDecadeCount = Math.max(...yearDecades.map(b => b.count), 1);

  const yearIndividual = (() => {
    if (visibleResults.length === 0) return [] as { label: string; year: number; count: number }[];
    const yearSet = new Set(visibleResults.map(r => r.year));
    return Array.from(yearSet).sort((a, b) => a - b).map(y => ({
      label: String(y),
      year: y,
      count: visibleResults.filter(r => r.year === y).length,
    }));
  })();
  const maxYearCount = Math.max(...yearIndividual.map(b => b.count), 1);

  const sortLabel = sortMode === "score" ? "Relevance"
    : sortMode === "year-desc" ? "Year ↓"
    : sortMode === "year-asc" ? "Year ↑"
    : "Field Distance";

  // §11: export the current (filtered, sorted) result set for a reference manager.
  const handleExport = (format: "ris" | "bib") => {
    const items: Citable[] = displayResults.map(r => ({
      title: r.title, authors: r.authors, year: r.year,
      journal: r.journal, doi: r.url, url: r.url,
    }));
    if (format === "ris") {
      downloadText("puzzle-results.ris", toRis(items), "application/x-research-info-systems");
    } else {
      downloadText("puzzle-results.bib", toBibtex(items), "application/x-bibtex");
    }
    setExportOpen(false);
  };

  // §14a: side-by-side comparison. Toggle a paper into the compare set; the
  // modal (opened from the floating bar) lines up 2+ papers on shared fields.
  const toggleCompare = (id: number) => {
    setCompareIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };
  const comparePapers = results.filter(r => compareIds.has(r.id));

  const hasPrevChats = searchHistory.length > 0;
  // 2026-06-18 (Sidebar redesign): the home sidebar is now ALWAYS present on the
  // empty screen (Gemini/Claude-style global rail), not gated on history. It
  // carries brand, New-search, history, and the account/sign-in block at the
  // bottom. Collapsed = 64px icon rail; expanded = 280px. Width still feeds the
  // canvas + prompt-block horizontal offset so the greeting stays centred in the
  // remaining space.
  const sidebarW = prevSidebarCollapsed ? 64 : 280;

  if (authLoading) {
    return <div style={{ minHeight: "100vh", background: "#080C10" }} />;
  }

  return (
    <div className={`${styles.shell} ${appState === "empty" ? styles.shellDark : ""}`}>
      {showLogin && <LoginGate onClose={() => setShowLogin(false)} />}

      {/* ── Persistent header ─────────────────────────────────────────────────
          2026-06-18 (Sidebar redesign): the header is now hidden on the empty
          screen — there, the new full-height sidebar is the chrome and owns the
          wordmark, Terms/Privacy and the account/sign-in block (Gemini/Claude
          pattern). On loading/results the header stays exactly as before so that
          view is untouched. */}
      {appState !== "empty" && (
        <header className={`${styles.appHeader} ${styles.appHeaderLight}`}>
          <button className={styles.appHeaderWordmark} onClick={handleBack}>Humboldt</button>
          <nav className={styles.appHeaderLinks}>
            <a href="/terms" className={styles.appHeaderLink}>Terms</a>
            <span className={styles.appHeaderDot}>·</span>
            <a href="/privacy" className={styles.appHeaderLink}>Privacy</a>
            <span className={styles.appHeaderDot}>·</span>
            {session ? (
              <button className={styles.appHeaderLink} onClick={() => supabase.auth.signOut()}>
                {firstName ? `Sign out (${firstName})` : "Sign out"}
              </button>
            ) : (
              <button className={styles.appHeaderLink} onClick={() => setShowLogin(true)}>
                Sign in
              </button>
            )}
          </nav>
        </header>
      )}

      {/* ── Canvas (empty state only) ──────────────────────────────────────── */}
      <div
        className={styles.canvasLayer}
        style={{
          opacity: appState !== "empty" ? 0 : 1,
          transition: "opacity 600ms cubic-bezier(0.23,1,0.32,1), left 300ms cubic-bezier(0.23,1,0.32,1)",
          pointerEvents: appState === "empty" ? "auto" : "none",
          left: appState === "empty" ? `${sidebarW}px` : "0px",
        }}
      >
        <HCanvas charColor="247,243,238" outsideAlpha={0} greetingText={greetingText} interactive={appState === "empty"} />
      </div>

      {/* ── Blobs ─────────────────────────────────────────────────────────── */}
      {appState === "empty" && (
        <div className={styles.blobs} aria-hidden="true">
          <div className={`${styles.blob} ${styles.blobAmber}`} />
          <div className={`${styles.blob} ${styles.blobTeal}`} />
          <div className={`${styles.blob} ${styles.blobGold}`} />
        </div>
      )}

      {/* ── STATE 1: Empty ────────────────────────────────────────────────── */}
      {appState === "empty" && (
        <div className={styles.emptyOverlay}>
          {/* ── Home sidebar (2026-06-18 redesign) ─────────────────────────────
              Gemini/Claude-style global rail rendered in Humboldt's own design
              language (serif wordmark, dark glass panel, mono labels). Always
              present on the empty screen. Top → bottom: brand + collapse,
              New-search, recent history, then the account / sign-in block pinned
              to the bottom. Collapses to a 64px icon rail. Replaces the old
              history-only `prevSidebar` (which only appeared once you had
              history and put sign-in up in the header). */}
          <aside className={prevSidebarCollapsed ? `${styles.homeSidebar} ${styles.homeSidebarCollapsed}` : styles.homeSidebar}>

            {/* Brand row + collapse toggle */}
            <div className={styles.sbBrandRow}>
              {!prevSidebarCollapsed && <span className={styles.sbWordmark}>Humboldt</span>}
              <button
                className={styles.sbIconBtn}
                onClick={() => setPrevSidebarCollapsed(v => !v)}
                aria-label={prevSidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                title={prevSidebarCollapsed ? "Expand" : "Collapse"}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="4" width="18" height="16" rx="2" />
                  <line x1="9" y1="4" x2="9" y2="20" />
                </svg>
              </button>
            </div>

            {/* New search */}
            <button className={styles.sbNewBtn} onClick={startNewSearch} title="New search" aria-label="New search">
              <svg className={styles.sbNewIcon} width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <line x1="12" y1="5" x2="12" y2="19" /><line x1="5" y1="12" x2="19" y2="12" />
              </svg>
              {!prevSidebarCollapsed && <span className={styles.sbNewLabel}>New search</span>}
            </button>

            {/* Recent history */}
            <div className={styles.sbHistory}>
              {!prevSidebarCollapsed && (
                <>
                  <div className={styles.sbSectionLabel}>Recent</div>
                  {hasPrevChats ? (
                    <div className={styles.sbHistoryList}>
                      {searchHistory.map(c => (
                        <button
                          key={c.id}
                          className={styles.sbHistoryItem}
                          onClick={() => runSearch(c.query, mode)}
                          title={c.query}
                        >
                          <span className={styles.sbHistoryQuery}>{c.query}</span>
                          <span className={styles.sbHistoryMeta}>{relativeTime(c.timestamp)}</span>
                        </button>
                      ))}
                    </div>
                  ) : (
                    <p className={styles.sbHistoryEmpty}>
                      {session
                        ? "Your searches will show up here."
                        : "Sign in to save your search history."}
                    </p>
                  )}
                </>
              )}
            </div>

            {/* Footer: legal links + account / sign-in pinned to the bottom */}
            <div className={styles.sbFooter}>
              {!prevSidebarCollapsed && (
                <nav className={styles.sbLinks}>
                  <a href="/terms" className={styles.sbLink}>Terms</a>
                  <span className={styles.sbLinkDot}>·</span>
                  <a href="/privacy" className={styles.sbLink}>Privacy</a>
                </nav>
              )}
              {session ? (
                <div className={styles.sbAccount}>
                  <span className={styles.sbAvatar} aria-hidden="true">
                    {(firstName || user?.email || "?").slice(0, 1).toUpperCase()}
                  </span>
                  {!prevSidebarCollapsed && (
                    <div className={styles.sbAccountMeta}>
                      <span className={styles.sbAccountName}>{firstName || user?.email}</span>
                      <button className={styles.sbSignOut} onClick={() => supabase.auth.signOut()}>
                        Sign out
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <button className={styles.sbSignIn} onClick={() => setShowLogin(true)} title="Sign in" aria-label="Sign in">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" /><circle cx="12" cy="7" r="4" />
                  </svg>
                  {!prevSidebarCollapsed && <span>Sign in</span>}
                </button>
              )}
            </div>
          </aside>

          <div
            className={styles.emptyGroup}
            style={{
              left: `calc(50% + ${sidebarW / 2}px)`,
              transition: "left 300ms cubic-bezier(0.23, 1, 0.32, 1)",
            }}
          >
            <div className={searchFocused ? `${styles.searchWrap} ${styles.searchWrapFocused}` : styles.searchWrap}>
              <form onSubmit={e => { e.preventDefault(); runSearch(inputValue, mode); }}>
                <input
                  ref={emptySearchRef}
                  className={styles.searchInput}
                  type="text"
                  value={inputValue}
                  onChange={e => setInputValue(e.target.value)}
                  onFocus={() => setSearchFocused(true)}
                  onBlur={() => setSearchFocused(false)}
                  placeholder="Describe a problem, mechanism, or hypothesis in your own words…"
                  autoComplete="off"
                  spellCheck={false}
                />
                <button type="submit" className={styles.searchBtn} aria-label="Search"><IconArrowRight /></button>
              </form>
            </div>
            <p className={styles.searchCounter}>— PAPERS · — FIELDS · — CROSS-DOMAIN HYPOTHESES</p>

            {/* Retrieval mode, available BEFORE searching (2026-06-13). On the empty
                screen this just sets the preference for the next search. */}
            <div className={styles.emptyControls}>
              <div className={styles.emptyCtrlGroup}>
                <span className={styles.emptyCtrlLabel}>Retrieval</span>
                <div className={styles.emptyCtrlSeg} role="group" aria-label="Retrieval mode">
                  {renderModeButtons(styles.emptyCtrlBtn, styles.emptyCtrlBtnActive)}
                </div>
              </div>
            </div>
            {/* Explain the chosen lens before searching (§A/§C) so Fused/Topical/
                Structural isn't opaque jargon on first use. */}
            <p className={styles.emptyModeExplain}>
              {MODE_OPTS.find(m => m.key === mode)?.tip}
            </p>

            {/* 2026-06-16: these are FORMAT examples, not a curated prompt bank.
                A researcher reads canned questions as cherry-picked best cases,
                which erodes trust — so we label them honestly and lead with
                "ask in your own words." They stay clickable as a low-friction
                way to see the shape of a query, not as showcase demos.
                2026-06-18: copy tightened to a single line so the block no longer
                overflows the viewport (was a 2-line label that pushed the pills
                off the bottom on shorter screens). */}
            <p className={styles.suggestLabel}>
              Examples of the shape that works — or just ask in your own words:
            </p>
            <div className={styles.suggestPills}>
              {SUGGESTIONS.map(s => (
                <button key={s} className={styles.suggestPill} onClick={() => { setInputValue(s); runSearch(s, mode); }}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── STATE 2: Loading ──────────────────────────────────────────────── */}
      {appState === "loading" && (
        <div className={styles.loadingLayer}>
          <div className={styles.loaderWrapper}>
            <div className={styles.loaderLetters}>
              {"Thinking".split("").map((letter, i) => (
                <span
                  key={i}
                  className={styles.loaderLetter}
                  style={{ animationDelay: `${i * 0.08}s, 0s` }}
                >
                  {letter}
                </span>
              ))}
            </div>
            <div className={styles.loader}>
              <div className={styles.loaderFill} />
            </div>
          </div>
        </div>
      )}

      {/* ── STATE 3: Results ──────────────────────────────────────────────── */}
      {appState === "results" && (
        <div className={styles.resultsLayer}>

          {openDropdown && (
            <div className={styles.filterBackdrop} onClick={() => setOpenDropdown(null)} />
          )}

          {/* ── LEFT COLUMN ────────────────────────────────────────────────── */}
          <div className={styles.leftCol}>

            {/* Search box */}
            <div className={styles.oaSearchWrap}>
              <div className={styles.oaSearchBox}>
                <svg className={styles.oaSearchIcon} width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
                </svg>
                <input
                  className={styles.oaSearchInput}
                  type="text"
                  value={inputValue}
                  onChange={e => setInputValue(e.target.value)}
                  onKeyDown={e => e.key === "Enter" && runSearch(inputValue, mode)}
                />
                <button className={styles.oaSearchClear} onClick={handleBack} aria-label="Clear"><IconX /></button>
              </div>
            </div>

            {/* Retrieval-mode switch (2026-06-13) — re-runs the query against the
                fused / P2 / P3 endpoint. Distinct from filters: it changes what
                the backend retrieves, not just what's shown. */}
            <div className={styles.modeRow}>
              <span className={styles.modeLabel}>Retrieval</span>
              <div className={styles.modeSeg} role="group" aria-label="Retrieval mode">
                {renderModeButtons(styles.modeSegBtn, styles.modeSegBtnActive)}
              </div>
            </div>
            {/* In-context explanation of the active lens (§C) — so the meaning of
                Fused/Topical/Structural isn't hidden behind a hover tooltip. */}
            <div className={styles.modeExplain}>
              {MODE_OPTS.find(m => m.key === mode)?.tip}
            </div>

            {/* Filter bar */}
            <div className={styles.oaFilterBar}>

              <button
                className={(sortMode === "year-asc" || sortMode === "year-desc")
                  ? `${styles.oaFilterPill} ${styles.oaFilterPillActive}`
                  : styles.oaFilterPill}
                onClick={() => setSortMode(prev =>
                  prev === "year-asc" ? "year-desc" :
                  prev === "year-desc" ? "score" : "year-asc"
                )}
              >
                Year
                <span className={styles.oaArrow}>
                  {sortMode === "year-asc" ? " ↑" : sortMode === "year-desc" ? " ↓" : " ▾"}
                </span>
              </button>

              {/* §11: export the current result set to a reference manager
                  (.ris for EndNote/Zotero/Mendeley, .bib for LaTeX). */}
              <div className={styles.filterPillWrap}>
                <button
                  className={styles.oaFilterPill}
                  onClick={() => setExportOpen(v => !v)}
                  title="Export these results for a reference manager"
                >
                  Export<span className={styles.oaArrow}> ▾</span>
                </button>
                {exportOpen && (
                  <div className={styles.filterDropdown}>
                    <div className={styles.filterDropdownNote}>
                      Export {displayResults.length} result{displayResults.length === 1 ? "" : "s"}
                    </div>
                    <button className={styles.filterDropdownRow} onClick={() => handleExport("ris")}>
                      RIS (.ris) — EndNote, Zotero, Mendeley
                    </button>
                    <button className={styles.filterDropdownRow} onClick={() => handleExport("bib")}>
                      BibTeX (.bib) — LaTeX
                    </button>
                  </div>
                )}
              </div>

              <div className={styles.filterPillWrap}>
                <button
                  className={activeFilters.size < results.length ? `${styles.oaFilterPill} ${styles.oaFilterPillActive}` : styles.oaFilterPill}
                  onClick={() => toggleDropdown("field")}
                >
                  Field <span className={styles.oaArrow}><IconChevronDown /></span>
                </button>
                {openDropdown === "field" && (
                  <div className={styles.filterDropdown}>
                    {allFields.map(field => (
                      <button
                        key={field}
                        className={activeFilters.has(field) ? `${styles.filterDropdownRow} ${styles.filterDropdownRowActive}` : styles.filterDropdownRow}
                        onClick={() => toggleFilter(field)}
                      >
                        <span className={styles.filterDropdownCheck}>
                          {activeFilters.has(field) ? <IconCheck /> : null}
                        </span>
                        <span className={styles.filterDropdownLabel}>{domainLabel(field)}</span>
                        <span className={styles.filterDropdownCount}>{fieldCount(field)}</span>
                      </button>
                    ))}
                    <div className={styles.filterDropdownDivider} />
                    <button className={styles.filterDropdownRow} onClick={clearAllFilters}>Clear filters</button>
                  </div>
                )}
              </div>

              {/* Strength floor (Phase 3) */}
              <div className={styles.filterPillWrap}>
                <button
                  className={strengthFloor !== "all" ? `${styles.oaFilterPill} ${styles.oaFilterPillActive}` : styles.oaFilterPill}
                  onClick={() => toggleDropdown("strength")}
                  title={STRENGTH_TOOLTIP}
                >
                  Strength <span className={styles.oaArrow}><IconChevronDown /></span>
                </button>
                {openDropdown === "strength" && (
                  <div className={styles.filterDropdown}>
                    {STRENGTH_FLOOR_OPTS.map(opt => (
                      <button
                        key={opt.key}
                        className={strengthFloor === opt.key ? `${styles.filterDropdownRow} ${styles.filterDropdownRowActive}` : styles.filterDropdownRow}
                        onClick={() => { setStrengthFloor(opt.key); setOpenDropdown(null); }}
                      >
                        <span className={styles.filterDropdownCheck}>{strengthFloor === opt.key ? <IconCheck /> : null}</span>
                        <span className={styles.filterDropdownLabel}>{opt.label}</span>
                      </button>
                    ))}
                    <div className={styles.filterDropdownDivider} />
                    <div className={styles.filterDropdownNote}>{STRENGTH_TOOLTIP}</div>
                  </div>
                )}
              </div>

              {/* Mechanism / pattern filter — plain labels + counts (Phase 3) */}
              {allMechs.length > 0 && (
                <div className={styles.filterPillWrap}>
                  <button
                    className={mechNarrowed ? `${styles.oaFilterPill} ${styles.oaFilterPillActive}` : styles.oaFilterPill}
                    onClick={() => toggleDropdown("mech")}
                  >
                    Pattern <span className={styles.oaArrow}><IconChevronDown /></span>
                  </button>
                  {openDropdown === "mech" && (
                    <div className={styles.filterDropdown}>
                      {allMechs
                        .slice()
                        .sort((a, b) => mechCount(b) - mechCount(a))
                        .map(m => (
                          <button
                            key={m}
                            className={activeMechs.has(m) ? `${styles.filterDropdownRow} ${styles.filterDropdownRowActive}` : styles.filterDropdownRow}
                            onClick={() => toggleMech(m)}
                            title={mechanismTooltip(m) || undefined}
                          >
                            <span className={styles.filterDropdownCheck}>{activeMechs.has(m) ? <IconCheck /> : null}</span>
                            <span className={styles.filterDropdownLabel}>{mechanismLabel(m)}</span>
                            <span className={styles.filterDropdownCount}>{mechCount(m)}</span>
                          </button>
                        ))}
                      <div className={styles.filterDropdownDivider} />
                      <button className={styles.filterDropdownRow} onClick={() => setActiveMechs(new Set(allMechs))}>
                        Select all patterns
                      </button>
                    </div>
                  )}
                </div>
              )}

              <button
                className={crossDomainOnly ? `${styles.oaFilterPill} ${styles.oaFilterPillActive}` : styles.oaFilterPill}
                onClick={() => setCrossDomainOnly(v => !v)}
              >
                {crossDomainOnly ? "Cross-domain" : "Type"} <span className={styles.oaArrow}><IconChevronDown /></span>
              </button>

            </div>

            {/* ── Active-filters strip (Phase 3) ──────────────────────────────
                Always shows what's currently narrowed so the user never loses
                track (UI_UX_GUIDELINES.md Part 2). Each chip clears just itself. */}
            {anyFilterActive && (
              <div className={styles.activeFilterStrip}>
                <span className={styles.activeFilterStripLabel}>Filters</span>

                {strengthFloor !== "all" && (
                  <button
                    className={styles.activeFilterChip}
                    onClick={() => setStrengthFloor("all")}
                    title="Remove strength filter"
                  >
                    Min strength: {STRENGTH_FLOOR_OPTS.find(o => o.key === strengthFloor)?.label}
                    <span className={styles.activeFilterChipX}><IconX /></span>
                  </button>
                )}

                {crossDomainOnly && (
                  <button
                    className={styles.activeFilterChip}
                    onClick={() => setCrossDomainOnly(false)}
                    title="Show all papers"
                  >
                    Cross-domain only
                    <span className={styles.activeFilterChipX}><IconX /></span>
                  </button>
                )}

                {excludedFields.map(f => (
                  <button
                    key={`xf-${f}`}
                    className={`${styles.activeFilterChip} ${styles.activeFilterChipOff}`}
                    onClick={() => toggleFilter(f)}
                    title={`Re-include ${f}`}
                  >
                    Field hidden: {domainLabel(f)}
                    <span className={styles.activeFilterChipX}><IconX /></span>
                  </button>
                ))}

                {excludedMechs.map(m => (
                  <button
                    key={`xm-${m}`}
                    className={`${styles.activeFilterChip} ${styles.activeFilterChipOff}`}
                    onClick={() => toggleMech(m)}
                    title={`Re-include ${mechanismLabel(m)}`}
                  >
                    Pattern hidden: {mechanismLabel(m)}
                    <span className={styles.activeFilterChipX}><IconX /></span>
                  </button>
                ))}

                <button className={styles.activeFilterClear} onClick={clearAllFilters}>
                  Clear all
                </button>
              </div>
            )}

            {/* Query interpretation sentence (Phase 4) — the plain-language
                mechanism the engine read the query as (qnorm_phrase). Hidden
                when the classifier abstained. UI_UX_GUIDELINES.md Part 5.
                2026-06-15 (Phase 5): label was "Puzzle read your query as" —
                "Puzzle" is the internal codename and leaked into the UI. Now a
                neutral, professor-facing phrasing. */}
            {/* 2026-06-16: the literal qnorm neutral phrase ("oscillating tensile
                force on aligned pathways" …) was shown here as "Interpreted your
                query as". For most queries that phrase injects vocabulary the
                user never used (§8 single-phrase brittleness) and reads as a
                misread, not transparency. The plain-language "Routed as [family]"
                control below says the same routing fact without the garbled
                phrase, so the literal line is removed. `interpretation` is still
                fetched (kept for diagnostics) but no longer surfaced raw. */}

            {/* ── Terminology expansion (§1, 2026-07-10) ──────────────────────
                When the query used scientific shorthand ("Q", "IL-1β", "CNS"),
                the backend expanded it before embedding. Show the expansions so
                the expert can confirm we read their shorthand correctly — this
                was explicitly requested in the professor demo. */}
            {termExpansions.length > 0 && (
              <div className={styles.termExpandRow}>
                <span className={styles.termExpandLabel}>Read shorthand as</span>
                <div className={styles.termExpandChips}>
                  {termExpansions.map(t => (
                    <span key={t.term} className={styles.termExpandChip}>
                      <span className={styles.termExpandTerm}>{t.term}</span>
                      <span className={styles.termExpandArrow}><IconArrowRight /></span>
                      {t.expansion}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* ── Live ontology re-route (2026-06-16) ─────────────────────────
                The cascade-vs-threshold-vs-network boundary is an expert call,
                not an engineering one (ARCHITECTURE.md §7). Rather than ask the
                researcher to rule on it in the abstract, let them re-route the
                query under their own label and see what changes in the results,
                live. Auto by default; pinning re-runs in fused mode. */}
            {mode === "fused" && (routedFamily || forcedFamily) && (
              <div className={styles.rerouteRow}>
                <span className={styles.rerouteLabel}>Routed as</span>
                <div className={styles.filterPillWrap}>
                  <button
                    className={familyForced ? `${styles.reroutePill} ${styles.reroutePillForced}` : styles.reroutePill}
                    onClick={() => setRerouteOpen(v => !v)}
                    title="Re-route this query under a different mechanism family and re-run"
                  >
                    {mechanismLabel(forcedFamily || routedFamily || "")}
                    {familyForced && <span className={styles.rerouteForcedTag}>pinned</span>}
                    <span className={styles.oaArrow}><IconChevronDown /></span>
                  </button>
                  {rerouteOpen && (
                    <div className={styles.filterDropdown}>
                      <div className={styles.filterDropdownNote}>
                        Re-route under a different mechanism — the results re-run live.
                      </div>
                      {familyForced && (
                        <button
                          className={styles.filterDropdownRow}
                          onClick={() => rerouteTo(null)}
                        >
                          <span className={styles.filterDropdownLabel}>↺ Back to auto-classify</span>
                        </button>
                      )}
                      <div className={styles.filterDropdownDivider} />
                      {ALL_FAMILIES.map(fk => {
                        const d = FAMILY_DEPTH[fk];
                        const current = (forcedFamily || routedFamily) === fk;
                        return (
                          <button
                            key={fk}
                            className={current ? `${styles.filterDropdownRow} ${styles.filterDropdownRowActive}` : styles.filterDropdownRow}
                            onClick={() => d.routable ? rerouteTo(fk) : undefined}
                            disabled={!d.routable}
                            title={d.routable
                              ? `${d.papers} papers · ${d.domains} domains${d.thin ? " · thin corpus" : ""}`
                              : "No distinct neutral phrase — can't re-route under this family"}
                          >
                            <span className={styles.filterDropdownCheck}>{current ? <IconCheck /> : null}</span>
                            <span className={styles.filterDropdownLabel}>
                              {mechanismLabel(fk)}
                              {!d.routable && <span className={styles.rerouteMuted}> (not routable)</span>}
                              {d.routable && d.thin && <span className={styles.rerouteThin}> thin</span>}
                            </span>
                            <span className={styles.filterDropdownCount}>{d.papers}</span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
                {familyForced && (
                  <button className={styles.rerouteReset} onClick={() => rerouteTo(null)}>
                    reset
                  </button>
                )}
              </div>
            )}

            {/* 2026-06-16: the "Matching on [top-4 mechanisms]" row was removed.
                It aggregated mechanisms across the whole result set (always 4
                chips by raw count), so it surfaced noise — Threshold effect /
                Amplification / Decay on an oscillation query — and duplicated
                two signals that are already authoritative: "Routed as [family]"
                (how the query routed) above, and the Mechanism Cluster facet card
                (what the results actually carry) on the right. */}

            {/* Topical-fit hint (§C) — nudge to the in-domain lens when Fused looks
                like it buried a topically-perfect answer under weak filler. */}
            {topicalHint && (
              <div className={styles.topicalHint} role="status" aria-live="polite">
                <span className={styles.topicalHintText}>
                  This looks like an in-domain question. Papers on your exact topic
                  are under <strong>Topical</strong>.
                </span>
                <button className={styles.topicalHintBtn} onClick={() => changeMode("p2")}>
                  See Topical <IconArrowRight />
                </button>
              </div>
            )}

            {/* Results count + sort */}
            <div className={styles.oaResultsHeader}>
              <span className={styles.oaResultsCount}>
                {switching ? "Loading…" : `about ${displayResults.length} works`}
              </span>
              <div className={styles.filterPillWrap}>
                <button
                  className={sortMode !== "score" ? `${styles.oaResultsSort} ${styles.oaResultsSortActive}` : styles.oaResultsSort}
                  onClick={() => toggleDropdown("sort")}
                >
                  {sortLabel} <span className={styles.oaArrow}><IconChevronDown /></span>
                </button>
                {openDropdown === "sort" && (
                  <div className={`${styles.filterDropdown} ${styles.filterDropdownRight}`}>
                    {([
                      { key: "score",      label: "Relevance" },
                      { key: "year-desc",  label: "Year (newest first)" },
                      { key: "year-asc",   label: "Year (oldest first)" },
                      { key: "field-dist", label: "Field Distance" },
                    ] as { key: "score" | "year-asc" | "year-desc" | "field-dist"; label: string }[]).map(opt => (
                      <button
                        key={opt.key}
                        className={sortMode === opt.key ? `${styles.filterDropdownRow} ${styles.filterDropdownRowActive}` : styles.filterDropdownRow}
                        onClick={() => { setSortMode(opt.key); setOpenDropdown(null); }}
                      >
                        <span className={styles.filterDropdownCheck}>{sortMode === opt.key ? <IconCheck /> : null}</span>
                        <span className={styles.filterDropdownLabel}>{opt.label}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* ── §14a: comparison bar + modal ────────────────────────────────
                Compare 2+ selected papers side by side on the fields that
                already exist (methods, mechanism, finding, venue). Mostly a view
                over data we already have — no new extraction. */}
            {compareIds.size > 0 && (
              <div className={styles.compareBar}>
                <span className={styles.compareBarCount}>{compareIds.size} selected to compare</span>
                <button
                  className={styles.compareBarOpen}
                  disabled={compareIds.size < 2}
                  onClick={() => setShowCompare(true)}
                  title={compareIds.size < 2 ? "Select at least 2 papers" : "Compare side by side"}
                >
                  Compare
                </button>
                <button className={styles.compareBarClear} onClick={() => { setCompareIds(new Set()); setShowCompare(false); }}>
                  Clear
                </button>
              </div>
            )}
            {showCompare && comparePapers.length >= 2 && (
              <div className={styles.compareOverlay} onClick={() => setShowCompare(false)}>
                <div className={styles.compareModal} onClick={e => e.stopPropagation()}>
                  <div className={styles.compareModalHead}>
                    <span>Comparing {comparePapers.length} papers</span>
                    <button className={styles.detailHeadClose} onClick={() => setShowCompare(false)} title="Close"><IconX /></button>
                  </div>
                  <div className={styles.compareScroll}>
                    <table className={styles.compareTable}>
                      <tbody>
                        <tr>
                          <th className={styles.compareRowKey}></th>
                          {comparePapers.map(p => (
                            <td key={p.id} className={styles.compareColHead}>
                              <span className={styles.compareColTitle}>{p.title}</span>
                              <button className={styles.compareColRemove} onClick={() => toggleCompare(p.id)} title="Remove"><IconX /></button>
                            </td>
                          ))}
                        </tr>
                        {([
                          ["Field", (p: Result) => domainLabel(p.field)],
                          ["Year", (p: Result) => String(p.year || "—")],
                          ["Source", (p: Result) => p.journal || "—"],
                          ["Access", (p: Result) => p.isOa === null ? "—" : p.isOa ? `Open (${p.oaStatus || "oa"})` : "Subscription"],
                          ["Mechanisms", (p: Result) => p.mechanism.map(mechanismLabel).join(", ") || "—"],
                          ["Methods", (p: Result) => p.methods || "—"],
                          ["What it found", (p: Result) => p.finding || p.plain || "—"],
                        ] as [string, (p: Result) => string][]).map(([label, get]) => (
                          <tr key={label}>
                            <th className={styles.compareRowKey}>{label}</th>
                            {comparePapers.map(p => (
                              <td key={p.id} className={styles.compareCell}>{get(p)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* ── Honesty banner (2026-06-16) ─────────────────────────────────
                For thin corners (hierarchical_load 54/3, oscillatory 40/7,
                diffusion, network) or sets with no real cross-domain hit, say so
                plainly instead of stretching a weak match into an "analogy." A
                credible "no confident match here" is more trustworthy than an
                answer that's always confident. */}
            {confidence && (
              <div
                className={`${styles.honestyBanner} ${confidence.tone === "abstain" ? styles.honestyAbstain : styles.honestyCaution}`}
                role="note"
              >
                <span className={styles.honestyIcon} aria-hidden="true">
                  {confidence.tone === "abstain" ? "⊘" : "△"}
                </span>
                <div className={styles.honestyText}>
                  <span className={styles.honestyTitle}>{confidence.title}</span>
                  <span className={styles.honestyDetail}>{confidence.detail}</span>
                </div>
              </div>
            )}

            {/* Results list */}
            <div className={styles.oaResultsList}>
              {/* Cache-MISS switch (mode/count/reroute): show skeleton cards in
                  place of the previous mode's results, so a loading mode is never
                  mistaken for the results already on screen. Cache hits skip this
                  entirely and swap in instantly. (2026-07-12) */}
              {switching && Array.from({ length: 6 }).map((_, i) => (
                <div key={`skel-${i}`} className={styles.skelItem} aria-hidden="true">
                  <div className={styles.skelScore}>
                    <div className={styles.skelChip} />
                  </div>
                  <div className={styles.skelBody}>
                    <div className={`${styles.skelLine} ${styles.skelTitle}`} />
                    <div className={`${styles.skelLine} ${styles.skelMeta}`} />
                    <div className={styles.skelTags}>
                      <div className={styles.skelTag} />
                      <div className={styles.skelTag} />
                    </div>
                    <div className={`${styles.skelLine} ${styles.skelText}`} />
                    <div className={`${styles.skelLine} ${styles.skelTextShort}`} />
                  </div>
                </div>
              ))}
              {!switching && shownResults.map(r => {
                // §8/§11: real backfilled author/journal metadata (was parseCite
                // on an always-empty cite string before OpenAlex backfill).
                const authors = r.authors.length ? formatAuthors(r.authors) : "";
                const journal = r.journal;
                const isActive = activeResult?.id === r.id;
                const inCompare = compareIds.has(r.id);
                return (
                  <div
                    key={r.id}
                    className={[
                      styles.oaResultItem,
                      isActive ? styles.oaResultItemActive : "",
                    ].filter(Boolean).join(" ")}
                    onClick={() => (isActive ? setActiveResult(null) : openResult(r))}
                  >
                    {/* ── Match strength (Phase 2) ──
                        Raw score (SIM 0.46) removed from the card face per
                        UI_UX_GUIDELINES.md Part 3/6 — strength is a visual band;
                        exact number stays in the detail pane. Hover for context.
                        (Surprise/Unexpectedness removed 2026-06-13.) */}
                    {(() => {
                      const s = strengthOf(r.score);
                      return (
                        <div className={styles.oaResultScore}>
                          <div
                            className={`${styles.strengthChip} ${styles[`strength_${s.level}`]}`}
                            title={STRENGTH_TOOLTIP}
                          >
                            <span className={styles.strengthBars} aria-hidden="true">
                              {[1, 2, 3, 4].map(i => (
                                <span
                                  key={i}
                                  className={i <= s.filled ? `${styles.strengthBar} ${styles.strengthBarOn}` : styles.strengthBar}
                                />
                              ))}
                            </span>
                            <span className={styles.strengthLabel}>{s.label}</span>
                          </div>
                          {/* §14a: add/remove this paper from the comparison set. */}
                          <button
                            className={inCompare ? `${styles.compareToggle} ${styles.compareToggleOn}` : styles.compareToggle}
                            onClick={(e) => { e.stopPropagation(); toggleCompare(r.id); }}
                            title={inCompare ? "Remove from comparison" : "Add to comparison"}
                            aria-pressed={inCompare}
                          >
                            {inCompare ? <><IconCheck /> Compare</> : "+ Compare"}
                          </button>
                        </div>
                      );
                    })()}

                    <div className={styles.oaResultBody}>
                      <span className={styles.oaResultTitle}>{r.title}</span>
                      {/* Meta line (Phase 4): lead with a color-coded domain
                          dot (consistent palette, lib/domains.ts). Author/journal
                          only render when present — the corpus has none yet, so
                          this avoids a stray leading dot. */}
                      <div className={styles.oaResultMeta}>
                        <span
                          className={styles.domainDot}
                          style={{ background: domainColor(r.field) }}
                          aria-hidden="true"
                        />
                        <span>{domainLabel(r.field)}</span>
                        <span className={styles.oaDot}>·</span>
                        <span>{r.year}</span>
                        {authors && (
                          <>
                            <span className={styles.oaDot}>·</span>
                            <span>{authors}</span>
                          </>
                        )}
                        {journal && (
                          <>
                            <span className={styles.oaDot}>·</span>
                            <em className={styles.oaJournal}>{journal}</em>
                          </>
                        )}
                        {r.crossDomain && (
                          <>
                            <span className={styles.oaDot}>·</span>
                            <span className={styles.oaCrossInline}>cross-domain</span>
                          </>
                        )}
                      </div>

                      {/* ── Analogy Bridge — cross-domain only ──
                          2026-06-13 (Phase 1): mechanism labels were rendered as
                          code (spaces → underscores). RESULTS_PRESENTATION.md
                          Part 1 forbids showing internal labels raw; now plain
                          chips routed through mechanismLabel().
                          2026-06-15 (Phase 5): the one-line "why" now prefers the
                          backend's grounded, domain-neutral shared-structure
                          sentence (connection.shared_class) — the same line the
                          detail panel emphasizes — so the card reads in plain
                          language and matches the panel. Falls back to the
                          structural principle (humanized) only when the backend
                          abstained, so a card never goes blank. */}
                      {r.crossDomain && (
                        <div className={styles.analogyBridge}>
                          <div className={styles.analogyMechRow}>
                            {r.mechanism.slice(0, 2).map(m => (
                              <span key={m} className={styles.analogyMechChip} title={mechanismTooltip(m) || undefined}>
                                {mechanismLabel(m)}
                              </span>
                            ))}
                          </div>
                          {(r.connection?.shared_class || r.whyMatched) && (
                            <p className={styles.analogyWhy}>
                              {r.connection?.shared_class || humanizeLabel(r.whyMatched)}
                            </p>
                          )}
                          {/* Low-friction inline flag (2026-06-16): the highest-
                              value signal ("wrong mechanism") shouldn't require
                              opening the panel and scrolling to the bottom. One
                              tap here; toggles, and stays in sync with the panel. */}
                          {(() => {
                            const flag = cardFlagOf(r);
                            return (
                              <div className={styles.cardFlagRow}>
                                <button
                                  className={flag === "wrong_mechanism" ? `${styles.cardFlagBtn} ${styles.cardFlagBtnActive}` : styles.cardFlagBtn}
                                  onClick={e => flagCard(e, r, "wrong_mechanism")}
                                  aria-pressed={flag === "wrong_mechanism"}
                                  title={flag === "wrong_mechanism" ? "You flagged this as the wrong mechanism — click to undo" : "Flag this match as the wrong mechanism"}
                                >
                                  {flag === "wrong_mechanism"
                                    ? <><IconFlag filled /> You flagged: wrong mechanism</>
                                    : <><IconFlag /> Flag as wrong mechanism</>}
                                </button>
                                {flag === "good" && (
                                  <span className={styles.cardFlagGood}><IconCheck /> Marked good</span>
                                )}
                              </div>
                            );
                          })()}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              {/* Weak-match divider (§D): reveal the collapsed low-confidence tail. */}
              {!switching && collapseWeak && (
                <button className={styles.weakDivider} onClick={() => setShowWeak(true)}>
                  Show {weakResults.length} weaker match{weakResults.length === 1 ? "" : "es"}
                  <span className={styles.weakDividerHint}> · lower-confidence</span>
                </button>
              )}
              {!switching && displayResults.length === 0 && (
                <p className={styles.oaNoResults}>No results match current filters.</p>
              )}
            </div>
          </div>

          {/* ── RIGHT COLUMN ───────────────────────────────────────────────── */}
          <div
            className={switching ? `${styles.rightCol} ${styles.colUpdating}` : styles.rightCol}
            style={activeResult ? { background: "#FFFFFF" } : {}}
          >

            {activeResult ? (
              /* ── Detail panel ──────────────────────────────────────────── */
              <div className={styles.detailPanel} key={activeResult.id}>

                <div className={styles.detailHead}>
                  <span className={styles.detailHeadLabel}>
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>
                    </svg>
                    Work
                  </span>
                  <button className={styles.detailHeadClose} onClick={() => setActiveResult(null)} title="Close"><IconX /></button>
                </div>

                <div className={styles.detailBody}>
                  <h2 className={styles.detailTitle}>{activeResult.title}</h2>
                  <div className={styles.detailLinkRow}>
                    <a href={activeResult.url} target="_blank" rel="noopener noreferrer" className={styles.detailLinkBtn}>
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                        <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/>
                      </svg>
                      View Paper
                    </a>
                  </div>
                  {/* ── At-a-glance strip (redesign 2026-07-11) ──────────────────
                      Primary "should I care" signals as chips (domain, match
                      strength / exact-match, cross-domain) — visually distinct
                      from the quieter reference metadata (Year/Authors/Source/
                      Access) below them. Was 7 flat, equal-weight rows; the
                      exact-match/cross-domain signals were easy to miss sitting
                      next to open-access status. */}
                  <div className={styles.detailBlock}>
                    <div className={styles.detailChipsRow}>
                      <span className={`${styles.detailChip} ${styles.detailChipDomain}`}>
                        <span
                          className={styles.domainDot}
                          style={{ background: domainColor(activeResult.field) }}
                          aria-hidden="true"
                        />
                        {domainLabel(activeResult.field)}
                      </span>
                      {activeResult.lexicalMatch ? (
                        // §2: exact title/DOI pin — a literal lookup, not a
                        // similarity score. Say so instead of showing a 1.00 the
                        // user would read as "vector match".
                        <span
                          className={`${styles.detailChip} ${styles.detailChipExact}`}
                          title="You searched this paper's exact title or DOI, so it's pinned to the top — this is a direct lookup, not a similarity score."
                        >
                          {activeResult.lexicalMatch === "doi" ? "Exact DOI match" : "Exact title match"}
                        </span>
                      ) : (
                        <span className={styles.simTooltipWrap}>
                          <span className={`${styles.detailChip} ${styles.detailChipStrength}`}>
                            {strengthOf(activeResult.score).label} · {activeResult.score.toFixed(2)}
                          </span>
                          <span className={styles.simTooltip}>{activeResult.whyMatched || STRENGTH_TOOLTIP}</span>
                        </span>
                      )}
                      {activeResult.crossDomain && (
                        <span className={`${styles.detailChip} ${styles.detailChipCross}`}>Cross-domain</span>
                      )}
                    </div>
                    <div className={styles.detailSecondaryRows}>
                      <div className={styles.detailRow}>
                        <span className={styles.detailKey}>Year</span>
                        <span className={styles.detailVal}>{activeResult.year}</span>
                      </div>
                      {/* §11: real author/journal metadata (OpenAlex backfill). */}
                      {activeResult.authors.length > 0 && (
                        <div className={styles.detailRow}>
                          <span className={styles.detailKey}>Authors</span>
                          <span className={styles.detailVal}>{formatAuthors(activeResult.authors)}</span>
                        </div>
                      )}
                      {activeResult.journal && (
                        <div className={styles.detailRow}>
                          <span className={styles.detailKey}>Source</span>
                          <span className={styles.detailVal}>
                            {activeResult.journal}
                            {/* §8: venue quality signal, secondary — a quiet suffix,
                                never conflated with match strength. */}
                            {activeResult.venueCitedness !== null && activeResult.venueCitedness > 0 && (
                              <span
                                className={styles.venueMetric}
                                title="OpenAlex 2-year mean citedness for this venue — a rough, freely-available venue-impact signal. Not part of the match score."
                              >
                                · impact {activeResult.venueCitedness.toFixed(1)}
                              </span>
                            )}
                          </span>
                        </div>
                      )}
                      {/* §12: open-access indicator + free-fulltext link when any. */}
                      {activeResult.isOa !== null && (
                        <div className={styles.detailRow}>
                          <span className={styles.detailKey}>Access</span>
                          <span className={styles.detailVal}>
                            {activeResult.isOa ? (
                              activeResult.oaUrl ? (
                                <a href={activeResult.oaUrl} target="_blank" rel="noopener noreferrer" className={styles.oaLink}>
                                  Open access{activeResult.oaStatus ? ` (${activeResult.oaStatus})` : ""} ↗
                                </a>
                              ) : (
                                <span className={styles.oaBadge}>Open access{activeResult.oaStatus ? ` (${activeResult.oaStatus})` : ""}</span>
                              )
                            ) : (
                              <span className={styles.detailValMuted}>Subscription</span>
                            )}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* ── Abstract (redesign 2026-07-11): collapses by default ────
                      The grounded quote in "What this paper found" below already
                      surfaces the one sentence that matters most, so the full
                      abstract no longer needs to be expanded up front. The
                      duplicate "Open the source paper" link is removed — the
                      header's "View Paper" link is now the only external link in
                      the panel. */}
                  <div className={styles.detailBlock} ref={abstractRef}>
                    <div className={styles.detailBlockTitle}>Abstract</div>
                    {activeResult.abstract ? (
                      <>
                        <p className={abstractExpanded ? styles.detailAbstract : `${styles.detailAbstract} ${styles.detailAbstractCollapsed}`}>
                          {activeResult.abstract}
                        </p>
                        <button
                          type="button"
                          className={styles.detailAbstractToggle}
                          onClick={() => setAbstractExpanded(v => !v)}
                        >
                          {abstractExpanded ? "Show less ▴" : "Show full abstract ▾"}
                        </button>
                      </>
                    ) : (
                      <p className={styles.detailAbstractMissing}>
                        No abstract on file for this paper. The match rests on the
                        extracted mechanism alone — open the source before trusting it.
                      </p>
                    )}
                  </div>

                  {/* ── What this paper found (professor feedback §3/§5/§7) ──────
                      The paper-specific finding + the verbatim abstract sentence
                      it was drawn from (pass_1 source_span), plus the method that
                      produced it (2026-07-11: folded in rather than a separate
                      titled block). Rendered distinctly from "How this connects"
                      below so a domain expert sees BOTH levels — the concrete
                      claim and the shared abstraction — and never mistakes the
                      generic bridge phrase for the whole story. Quote is verbatim,
                      so it can be checked against the source, not a paraphrase.
                      ("In Plain Terms" — a generated one-liner — was dropped
                      2026-07-11: this grounded finding+quote does the same job
                      more trustworthily.) */}
                  {(activeResult.finding || activeResult.sourceSpan || activeResult.methods) && (
                    <div className={styles.detailBlock}>
                      <div className={styles.detailBlockTitle}>
                        What this paper found
                        {activeResult.findingConfidence === "HIGH" && (
                          <span className={`${styles.detailConfidence} ${styles.detailConfidenceHigh}`}>
                            stated directly
                          </span>
                        )}
                        {activeResult.findingConfidence === "LOW" && (
                          <span
                            className={`${styles.detailConfidence} ${styles.detailConfidenceLow}`}
                            title="The model judged the source sentence to state this finding only tentatively — read the quote before relying on it."
                          >
                            tentative
                          </span>
                        )}
                      </div>
                      {activeResult.finding && (
                        <p className={styles.detailFinding}>{activeResult.finding}</p>
                      )}
                      {activeResult.sourceSpan && (
                        <blockquote className={styles.detailQuote}>
                          “{activeResult.sourceSpan}”
                          <span className={styles.detailQuoteAttr}>
                            — verbatim from the abstract
                          </span>
                        </blockquote>
                      )}
                      {activeResult.methods && (
                        <p className={styles.detailRelevance}>
                          <strong>Method:</strong> {activeResult.methods}
                        </p>
                      )}
                    </div>
                  )}

                  {/* ── How this connects (redesign 2026-07-11) ──────────────────
                      Merges the old "How they connect" chain with "The
                      underlying pattern" (domain-neutral structural translation)
                      and the mechanism tags — three things that were previously
                      three separate top-level blocks, all really answering "what
                      is the bridge." Chain logic unchanged: paper step suppressed
                      on the abstain sentinel; falls back to whyMatched only when
                      the whole chain is empty. Surface-level badge shows ONCE,
                      here on the shared-structure step — not repeated below. */}
                  {(() => {
                    const c = activeConnection || {};
                    const abstained = (c.mechanism_paper || "").startsWith("Insufficient grounding");
                    const paperMech = abstained ? "" : c.mechanism_paper;
                    const hasChain = !!(c.mechanism_query || paperMech || c.shared_class);
                    const hasPattern = !!(activeResult.neutralInput || activeResult.neutralOutput ||
                      activeResult.systemDynamics || activeResult.structuralPrinciple);
                    return (
                      <div className={styles.detailBlock}>
                        <div className={styles.detailBlockTitle}>How this connects</div>
                        {hasChain ? (
                          <div className={styles.connChain}>
                            {c.mechanism_query && (
                              <div className={styles.connStep}>
                                <span className={styles.connStepTag}>Your question</span>
                                <p className={styles.connStepText}>{c.mechanism_query}</p>
                              </div>
                            )}
                            {paperMech && (
                              <div className={styles.connStep}>
                                <span className={styles.connStepTag}>
                                  This paper{activeResult.field ? ` · ${domainLabel(activeResult.field)}` : ""}
                                </span>
                                <p className={styles.connStepText}>{paperMech}</p>
                              </div>
                            )}
                            {c.shared_class && (
                              <div className={`${styles.connStep} ${styles.connStepShared}`}>
                                <span className={styles.connStepTag}>
                                  Shared structure
                                  {/* 2026-07-02: verify_hook.py explicitly checks whether this
                                      line names real shared causal structure or just shared
                                      vocabulary (Bartha's G6 — structural vs. surface analogy). */}
                                  {c.verify?.structural_or_surface === "SURFACE" && (
                                    <span className={styles.dispositionBadge} title="Reads as shared vocabulary, not a shared causal mechanism">
                                      Surface-level
                                    </span>
                                  )}
                                </span>
                                <p className={styles.connStepText}>{c.shared_class}</p>
                                <button type="button" className={styles.connVerify} onClick={scrollToAbstract}>
                                  Check this against the abstract ↓
                                </button>
                              </div>
                            )}
                          </div>
                        ) : explainLoading ? (
                          <p className={styles.detailRelevance}>
                            <span className={styles.tabSpinner} aria-hidden="true" /> Explaining this match…
                          </p>
                        ) : !hasPattern ? (
                          <p className={styles.detailRelevance}>
                            {activeResult.whyMatched ||
                              "A detailed explanation isn’t available for this match yet."}
                          </p>
                        ) : null}

                        {/* Domain-neutral structural translation (was "The
                            underlying pattern," relocated here 2026-07-11). */}
                        {hasPattern && (
                          <>
                            <div className={styles.detailSubheading}>Underlying pattern</div>
                            <p className={styles.detailGroundNote}>
                              Extracted from this paper (structural principle + system dynamics) —
                              the actual mechanism the match is built on, not a paraphrase.
                            </p>
                            {(activeResult.neutralInput || activeResult.neutralOutput) && (
                              <p className={styles.detailNeutralFlow}>
                                {activeResult.neutralInput && (
                                  <span className={styles.detailNeutralTerm}>{activeResult.neutralInput}</span>
                                )}
                                {activeResult.neutralInput && activeResult.neutralOutput && (
                                  <span className={styles.detailNeutralArrow}><IconArrowRight /></span>
                                )}
                                {activeResult.neutralOutput && (
                                  <span className={styles.detailNeutralTerm}>{activeResult.neutralOutput}</span>
                                )}
                              </p>
                            )}
                            {activeResult.systemDynamics && (
                              <p className={styles.detailRelevance}>{humanizeLabel(activeResult.systemDynamics)}</p>
                            )}
                            {activeResult.structuralPrinciple && (
                              <p className={styles.detailNeutralPrinciple}>{humanizeLabel(activeResult.structuralPrinciple)}</p>
                            )}
                          </>
                        )}

                        {activeResult.mechanism.length > 0 && (
                          <div className={styles.detailMechanisms}>
                            {activeResult.mechanism.map(m => (
                              <span key={m} className={styles.detailMechTag} title={mechanismTooltip(m) || undefined}>
                                {mechanismLabel(m)}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* ── How much to trust it (redesign 2026-07-11) ───────────────
                      Merges four previously-separate blocks (How it differs /
                      Where the analogy breaks / Applicable framework / Direction
                      to pursue) into one section with two labeled sub-areas:
                      "Limits" (differences + boundary — both describe where the
                      match falls short, just via two different backend fields)
                      and "Where this could lead" (framework + hypothesis — both
                      describe what to actually do with the connection). The
                      "Unverified" badge moves to this section's title, shown
                      once, since HOLD is a property of the whole connection's
                      trustworthiness, not just the hypothesis line. */}
                  {(() => {
                    const c = activeConnection || {};
                    const differences = c.verify?.relevant_differences;
                    const hasDifferences = Array.isArray(differences) && differences.length > 0;
                    const hasLimits = hasDifferences || !!c.boundary;
                    const hasDirection = !!(c.framework || c.hypothesis);
                    if (!hasLimits && !hasDirection) return null;
                    return (
                      <div className={styles.detailBlock}>
                        <div className={styles.detailBlockTitle}>
                          How much to trust it
                          {c.disposition === "HOLD" && (
                            <span className={styles.dispositionBadge} title={c.verify?.reason || "Unverified against the source abstract"}>
                              Unverified
                            </span>
                          )}
                        </div>

                        {hasLimits && (
                          <>
                            <div className={styles.detailSubheading}>Limits</div>
                            {hasDifferences && (
                              <ul className={styles.detailDiffList}>
                                {differences!.map((d, i) => (
                                  <li key={i} className={styles.detailDiffItem}>{d}</li>
                                ))}
                              </ul>
                            )}
                            {c.boundary && (
                              <p className={styles.detailCrossBridge}>{c.boundary}</p>
                            )}
                          </>
                        )}

                        {hasDirection && (
                          <>
                            <div className={styles.detailSubheading}>Where this could lead</div>
                            {c.framework && (
                              <p className={styles.detailCrossBridge}>{c.framework}</p>
                            )}
                            {c.hypothesis && (
                              <>
                                <p
                                  className={
                                    c.disposition === "HOLD"
                                      ? `${styles.detailHypothesis} ${styles.detailHypothesisHold}`
                                      : styles.detailHypothesis
                                  }
                                >
                                  {c.hypothesis}
                                </p>
                                {c.disposition === "HOLD" && c.verify?.reason && (
                                  <p className={styles.dispositionReason}>{c.verify.reason}</p>
                                )}
                              </>
                            )}
                          </>
                        )}
                      </div>
                    );
                  })()}

                  {/* ── Technical detail (Phase 4) ─────────────────────────────
                      Per-leg scores for the Technical Collaborator audience
                      (RESULTS_PRESENTATION.md Part 3). Collapsed by default so it
                      never competes with the plain-language presentation above. */}
                  <details className={styles.detailTech}>
                    <summary className={styles.detailTechSummary}>Technical detail</summary>
                    <div className={styles.detailTechBody}>
                      {/* 2026-06-15 (Phase 5): dropped the internal "P2"/"P3"
                          codes from these labels (RESULTS_PRESENTATION.md Part 1
                          forbids them in user-facing copy, even in this technical
                          disclosure). Plain labels, same numbers. */}
                      <div className={styles.detailRow}>
                        <span className={styles.detailKey}>Combined score</span>
                        <span className={styles.detailVal}>{activeResult.score.toFixed(3)}</span>
                      </div>
                      <div className={styles.detailRow}>
                        <span className={styles.detailKey}>Topical match</span>
                        <span className={styles.detailVal}>{activeResult.scoreP2.toFixed(3)}</span>
                      </div>
                      <div className={styles.detailRow}>
                        <span className={styles.detailKey}>Structural match</span>
                        <span className={styles.detailVal}>{activeResult.scoreP3.toFixed(3)}</span>
                      </div>
                      {activeResult.scoreCausal > 0 && (
                        <div className={styles.detailRow}>
                          <span className={styles.detailKey}>Causal</span>
                          <span className={styles.detailVal}>{activeResult.scoreCausal.toFixed(3)}</span>
                        </div>
                      )}
                      {activeResult.scoreRerank !== null && (
                        <div className={styles.detailRow}>
                          <span className={styles.detailKey}>Reranker</span>
                          <span className={styles.detailVal}>{activeResult.scoreRerank.toFixed(3)}</span>
                        </div>
                      )}
                    </div>
                  </details>

                  {/* ── Self-serve feedback (2026-06-16) ───────────────────────
                      Let the researcher flag a bad match THEMSELVES, in-product,
                      so the signal scales past someone logging it by hand
                      (PRODUCT/§6). Writes to Supabase result_feedback with a
                      localStorage fallback (lib/feedback.ts); the choice persists
                      and shows on re-open. */}
                  <div className={`${styles.detailBlock} ${styles.feedbackBlock}`}>
                    <div className={styles.detailBlockTitle}>Was this match right?</div>
                    <div className={styles.feedbackRow}>
                      <button
                        className={activeFeedback === "wrong_mechanism" ? `${styles.feedbackBtn} ${styles.feedbackBtnWrong}` : styles.feedbackBtn}
                        onClick={() => flagActive("wrong_mechanism")}
                        aria-pressed={activeFeedback === "wrong_mechanism"}
                      >
                        Wrong mechanism
                      </button>
                      <button
                        className={activeFeedback === "not_useful" ? `${styles.feedbackBtn} ${styles.feedbackBtnWrong}` : styles.feedbackBtn}
                        onClick={() => flagActive("not_useful")}
                        aria-pressed={activeFeedback === "not_useful"}
                      >
                        Not useful
                      </button>
                      <button
                        className={activeFeedback === "good" ? `${styles.feedbackBtn} ${styles.feedbackBtnGood}` : styles.feedbackBtn}
                        onClick={() => flagActive("good")}
                        aria-pressed={activeFeedback === "good"}
                      >
                        Good match
                      </button>
                    </div>
                    {activeFeedback && (
                      <p className={styles.feedbackThanks}>
                        Logged — thanks. Tap the same button again to undo.
                      </p>
                    )}
                  </div>
                </div>
              </div>

            ) : (
              /* ── Tabbed right column (2026-06-16): Insights | Graph ────── */
              <div className={styles.rightTabbed}>
                <div className={styles.rightTabs} role="tablist" aria-label="Right panel view">
                  <button
                    role="tab"
                    aria-selected={rightTab === "insights"}
                    className={rightTab === "insights" ? `${styles.rightTab} ${styles.rightTabActive}` : styles.rightTab}
                    onClick={() => setRightTab("insights")}
                  >
                    Insights
                  </button>
                  <button
                    role="tab"
                    aria-selected={rightTab === "graph"}
                    className={rightTab === "graph" ? `${styles.rightTab} ${styles.rightTabActive}` : styles.rightTab}
                    onClick={() => setRightTab("graph")}
                  >
                    Graph
                  </button>
                </div>

                {rightTab === "graph" ? (
                  <div className={styles.graphTabWrap}>
                    <GraphView
                      query={query}
                      results={displayResults}
                      activeId={null}
                      onSelect={(r) => openResult(r)}
                    />
                  </div>
                ) : (
              /* ── Facet cards (draggable) ──────────────────────────────── */
              <div className={styles.insightsScroll}>
                <div className={styles.facetGrid}>
                  {cardOrder.map(id => {

                    if (hiddenCards.has(id)) return null;
                    if (id === "bridge" && allCrossDomainFields.length === 0) return null;
                    if (id === "cluster" && mechClusters.length === 0) return null;

                    const cardCls = [
                      styles.facetCard,
                      draggingId === id ? styles.facetCardDragging : "",
                      dragOverId === id && draggingId !== id ? styles.facetCardDragOver : "",
                    ].filter(Boolean).join(" ");

                    const grip = (
                      <span className={styles.facetCardGrip} aria-hidden="true">
                        <svg width="10" height="14" viewBox="0 0 10 14" fill="currentColor">
                          <circle cx="3" cy="2" r="1.3"/><circle cx="7" cy="2" r="1.3"/>
                          <circle cx="3" cy="7" r="1.3"/><circle cx="7" cy="7" r="1.3"/>
                          <circle cx="3" cy="12" r="1.3"/><circle cx="7" cy="12" r="1.3"/>
                        </svg>
                      </span>
                    );

                    if (id === "year") return (
                      <div key="year" className={cardCls} draggable
                        onDragStart={e => handleCardDragStart(e, "year")}
                        onDragEnd={handleCardDragEnd}
                        onDragOver={e => handleCardDragOver(e, "year")}
                        onDragLeave={() => setDragOverId(null)}
                        onDrop={e => handleCardDrop(e, "year")}
                      >
                        <div className={styles.facetCardHead}>
                          {grip}
                          <svg className={styles.facetCardIcon} width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>
                          </svg>
                          <span className={styles.facetCardTitle}>Year</span>
                          <div className={styles.facetCardActions}>
                            <div className={styles.filterPillWrap}>
                              <button className={styles.facetCardMenuBtn} title="Options" onClick={() => toggleDropdown("menu-year")}><IconMore /></button>
                              {openDropdown === "menu-year" && (
                                <div className={`${styles.filterDropdown} ${styles.filterDropdownRight}`}>
                                  <button className={styles.filterDropdownRow} onClick={() => { setYearExpanded(v => !v); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>{yearExpanded ? "Collapse histogram" : "Expand histogram"}</span>
                                  </button>
                                  {(sortMode === "year-asc" || sortMode === "year-desc") && (
                                    <button className={styles.filterDropdownRow} onClick={() => { setSortMode("score"); setOpenDropdown(null); }}>
                                      <span className={styles.filterDropdownLabel}>Reset sort</span>
                                    </button>
                                  )}
                                  <div className={styles.filterDropdownDivider} />
                                  <button className={styles.filterDropdownRow} onClick={() => { hideCard("year"); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>Remove card</span>
                                  </button>
                                </div>
                              )}
                            </div>
                            <button className={styles.facetCardClose} title="Close" onClick={() => hideCard("year")}><IconX /></button>
                          </div>
                        </div>
                        <div className={styles.facetCardBody}>
                          <div className={styles.yearRange}>{yearMin} – {yearMax}</div>
                          <div className={styles.yearHisto} style={yearExpanded ? { height: 120 } : {}}>
                            {(yearExpanded ? yearIndividual : yearDecades).map((b, i) => (
                              <div key={i} className={styles.yearBarCol}>
                                <div className={styles.yearBarInner}>
                                  <div
                                    className={styles.yearBar}
                                    style={{ height: `${(b.count / (yearExpanded ? maxYearCount : maxDecadeCount)) * 100}%` }}
                                    title={`${b.label}: ${b.count} paper${b.count !== 1 ? "s" : ""}`}
                                  />
                                </div>
                                <span className={styles.yearBarLabel}>{b.label}</span>
                              </div>
                            ))}
                          </div>
                          <div className={styles.yearSortRow}>
                            <button
                              className={sortMode === "year-asc" ? `${styles.yearSortBtn} ${styles.yearSortBtnActive}` : styles.yearSortBtn}
                              onClick={() => setSortMode(sortMode === "year-asc" ? "score" : "year-asc")}
                            >Oldest first</button>
                            <button
                              className={sortMode === "year-desc" ? `${styles.yearSortBtn} ${styles.yearSortBtnActive}` : styles.yearSortBtn}
                              onClick={() => setSortMode(sortMode === "year-desc" ? "score" : "year-desc")}
                            >Newest first</button>
                          </div>
                        </div>
                      </div>
                    );

                    if (id === "crossdomain") return (
                      <div key="crossdomain" className={cardCls} draggable
                        onDragStart={e => handleCardDragStart(e, "crossdomain")}
                        onDragEnd={handleCardDragEnd}
                        onDragOver={e => handleCardDragOver(e, "crossdomain")}
                        onDragLeave={() => setDragOverId(null)}
                        onDrop={e => handleCardDrop(e, "crossdomain")}
                      >
                        <div className={styles.facetCardHead}>
                          {grip}
                          <svg className={styles.facetCardIcon} width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>
                          </svg>
                          <span className={styles.facetCardTitle}>Cross-Domain</span>
                          <div className={styles.facetCardActions}>
                            <div className={styles.filterPillWrap}>
                              <button className={styles.facetCardMenuBtn} title="Options" onClick={() => toggleDropdown("menu-crossdomain")}><IconMore /></button>
                              {openDropdown === "menu-crossdomain" && (
                                <div className={`${styles.filterDropdown} ${styles.filterDropdownRight}`}>
                                  <button className={styles.filterDropdownRow} onClick={() => { setCrossDomainOnly(v => !v); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>{crossDomainOnly ? "Show all papers" : "Cross-domain only"}</span>
                                  </button>
                                  <div className={styles.filterDropdownDivider} />
                                  <button className={styles.filterDropdownRow} onClick={() => { hideCard("crossdomain"); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>Remove card</span>
                                  </button>
                                </div>
                              )}
                            </div>
                            <button className={styles.facetCardClose} title="Close" onClick={() => hideCard("crossdomain")}><IconX /></button>
                          </div>
                        </div>
                        <div className={styles.facetCardBody}>
                          <div className={styles.cdStat}>
                            {(() => {
                              const r = 24, circ = 2 * Math.PI * r;
                              const offset = circ * (1 - crossDomainPct / 100);
                              return (
                                <svg className={styles.cdDonut} viewBox="0 0 64 64">
                                  <circle className={styles.cdDonutTrack} cx="32" cy="32" r={r} strokeWidth="8" />
                                  <circle className={styles.cdDonutFill} cx="32" cy="32" r={r} strokeWidth="8"
                                    strokeDasharray={circ}
                                    strokeDashoffset={offset}
                                  />
                                </svg>
                              );
                            })()}
                            <div>
                              <div className={styles.cdPct}>{crossDomainPct}%</div>
                              <div className={styles.cdSub}>{crossDomainCount} of {visibleResults.length} works</div>
                            </div>
                          </div>
                          <button
                            className={crossDomainOnly ? `${styles.facetMore} ${styles.facetMoreActive}` : styles.facetMore}
                            onClick={() => setCrossDomainOnly(v => !v)}
                          >{crossDomainOnly ? "← Show all papers" : "Cross-domain only →"}</button>
                        </div>
                      </div>
                    );

                    if (id === "bridge") return (
                      <div key="bridge" className={cardCls} draggable
                        onDragStart={e => handleCardDragStart(e, "bridge")}
                        onDragEnd={handleCardDragEnd}
                        onDragOver={e => handleCardDragOver(e, "bridge")}
                        onDragLeave={() => setDragOverId(null)}
                        onDrop={e => handleCardDrop(e, "bridge")}
                      >
                        <div className={styles.facetCardHead}>
                          {grip}
                          <svg className={styles.facetCardIcon} width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>
                          </svg>
                          <span className={styles.facetCardTitle}>Field Bridge</span>
                          <div className={styles.facetCardActions}>
                            <div className={styles.filterPillWrap}>
                              <button className={styles.facetCardMenuBtn} title="Options" onClick={() => toggleDropdown("menu-bridge")}><IconMore /></button>
                              {openDropdown === "menu-bridge" && (
                                <div className={`${styles.filterDropdown} ${styles.filterDropdownRight}`}>
                                  <button className={styles.filterDropdownRow} onClick={() => { setActiveFilters(new Set(results.map(r => r.field))); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>Show all fields</span>
                                  </button>
                                  <div className={styles.filterDropdownDivider} />
                                  <button className={styles.filterDropdownRow} onClick={() => { hideCard("bridge"); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>Remove card</span>
                                  </button>
                                </div>
                              )}
                            </div>
                            <button className={styles.facetCardClose} title="Close" onClick={() => hideCard("bridge")}><IconX /></button>
                          </div>
                        </div>
                        <div className={styles.facetCardBody}>
                          <div className={styles.bridgeOriginRow}>
                            <span className={styles.bridgeOriginDomain}>{domainLabel(queryDomain)}</span>
                            <span className={styles.bridgeOriginArrow}><IconArrowRight /></span>
                          </div>
                          <div className={styles.bridgeChips}>
                            {allCrossDomainFields.map(field => {
                              const included = activeFilters.has(field);
                              const count = results.filter(r => r.field === field).length;
                              return (
                                <button
                                  key={field}
                                  className={included ? `${styles.bridgeChip} ${styles.bridgeChipActive}` : `${styles.bridgeChip} ${styles.bridgeChipOff}`}
                                  onClick={() => toggleFilter(field)}
                                  title={included ? `Exclude ${domainLabel(field)}` : `Include ${domainLabel(field)}`}
                                >
                                  {domainLabel(field)}
                                  <span className={styles.bridgeChipCount}>{count}</span>
                                </button>
                              );
                            })}
                          </div>
                          {allCrossDomainFields.some(f => !activeFilters.has(f)) && (
                            <button className={styles.bridgeResetLink} onClick={() => setActiveFilters(new Set(results.map(r => r.field)))}>
                              ← Reset all fields
                            </button>
                          )}
                        </div>
                      </div>
                    );

                    if (id === "cluster") return (
                      <div key="cluster" className={cardCls} draggable
                        onDragStart={e => handleCardDragStart(e, "cluster")}
                        onDragEnd={handleCardDragEnd}
                        onDragOver={e => handleCardDragOver(e, "cluster")}
                        onDragLeave={() => setDragOverId(null)}
                        onDrop={e => handleCardDrop(e, "cluster")}
                      >
                        <div className={styles.facetCardHead}>
                          {grip}
                          <svg className={styles.facetCardIcon} width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                            <circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
                          </svg>
                          <span className={styles.facetCardTitle}>Mechanism Cluster</span>
                          <div className={styles.facetCardActions}>
                            <div className={styles.filterPillWrap}>
                              <button className={styles.facetCardMenuBtn} title="Options" onClick={() => toggleDropdown("menu-cluster")}><IconMore /></button>
                              {openDropdown === "menu-cluster" && (
                                <div className={`${styles.filterDropdown} ${styles.filterDropdownRight}`}>
                                  <button className={styles.filterDropdownRow} onClick={() => { hideCard("cluster"); setOpenDropdown(null); }}>
                                    <span className={styles.filterDropdownLabel}>Remove card</span>
                                  </button>
                                </div>
                              )}
                            </div>
                            <button className={styles.facetCardClose} title="Close" onClick={() => hideCard("cluster")}><IconX /></button>
                          </div>
                        </div>
                        <div className={styles.facetCardBody}>
                          <div className={styles.clusterRows}>
                            {mechClusters.slice(0, 6).map(([mech, count]) => (
                              <div key={mech} className={styles.clusterRow}>
                                <span className={styles.clusterName} title={mechanismTooltip(mech) || undefined}>{mechanismLabel(mech)}</span>
                                <div className={styles.clusterBarWrap}>
                                  <div className={styles.clusterBar} style={{ width: `${(count / mechClusters[0][1]) * 100}%` }} />
                                </div>
                                <span className={styles.clusterCount}>{count}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>
                    );

                    return null;
                  })}
                </div>

              </div>
                )}
              </div>
            )}

            {/* Undo toast */}
            {lastDismissed && (
              <div className={styles.undoToast}>
                <span className={styles.undoToastText}>Card dismissed</span>
                <button className={styles.undoToastBtn} onClick={undoDismiss}>Undo</button>
              </div>
            )}

          </div>

        </div>
      )}
    </div>
  );
}
