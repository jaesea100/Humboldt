// ── LOCAL-ONLY dev auth/data bypass ────────────────────────────────────────
//
// Lets the results screen render locally without a Supabase sign-in or a running
// backend, so the auth-gated UI (Topical-fit hint, weak-match collapse, skeleton
// switch, insights dim) can be verified in a dev browser.
//
// SAFETY — provably inert in production:
//   1. `process.env.NODE_ENV !== "production"` — Next.js statically replaces
//      NODE_ENV at build time and tree-shakes this branch out of prod builds.
//   2. AND requires `NEXT_PUBLIC_DEV_BYPASS_AUTH === "1"`, which only ever lives
//      in web/.env.local (git-ignored via `.env*.local`) — it is never committed.
// Both must hold. The real backend auth (PUZZLE_REQUIRE_AUTH on Railway) is
// untouched; this only affects the local dev client.
//
// This file is dead code unless the flag is set locally. It ships no bypass to
// production and grants no access to anything real.

import type { Session } from "@supabase/supabase-js";
import type { Result, SearchResponse, RetrievalMode } from "./api";

export const DEV_BYPASS =
  process.env.NODE_ENV !== "production" &&
  process.env.NEXT_PUBLIC_DEV_BYPASS_AUTH === "1";

// Minimal fake session so useAuth() reports "signed in" locally. The token is a
// throwaway string; it never reaches a real backend because mockSearch() below
// short-circuits the network call whenever DEV_BYPASS is on.
export const mockSession = {
  access_token: "dev-bypass-token",
  refresh_token: "dev-bypass-refresh",
  expires_in: 3600,
  token_type: "bearer",
  user: {
    id: "dev-bypass-user",
    email: "dev@localhost",
    user_metadata: { full_name: "Dev Local" },
    app_metadata: {},
    aud: "authenticated",
    created_at: new Date().toISOString(),
  },
} as unknown as Session;

// Build a full Result from a small partial, defaulting every field so the UI
// never hits an undefined.
function mk(p: Partial<Result> & { id: number; field: string; score: number; title: string }): Result {
  return {
    crossDomain: false,
    year: 2010,
    abstract: "Mock abstract for local UI verification. " .repeat(6),
    plain: "Mock plain-language summary of what this paper found.",
    cite: "",
    mechanism: [],
    url: "#",
    whyMatched: "A perturbation accumulates until it crosses a system threshold.",
    connection: {},
    neutralInput: "perturbation exceeding recovery threshold",
    neutralOutput: "irreversible state change",
    systemDynamics: "threshold_gating",
    structuralPrinciple: "threshold-driven failure",
    scoreP2: p.score,
    scoreP3: p.score,
    scoreCausal: 0,
    scoreRerank: null,
    methods: "Mock methods sentence describing the approach.",
    finding: "Mock stated finding sentence for the detail panel.",
    sourceSpan: "Verbatim mock abstract sentence.",
    findingConfidence: "HIGH",
    lexicalMatch: "",
    authors: ["A. Author", "B. Coauthor"],
    journal: "Journal of Mock Studies",
    publisher: "Mock Press",
    venueCitedness: null,
    isOa: true,
    oaStatus: "gold",
    oaUrl: "#",
    ...p,
  };
}

// Per-mode fixtures crafted to exercise the UI states:
//  · fused → 1 strong in-domain hit + a mostly-weak cross-domain tail
//    (triggers the Topical-fit hint AND the weak-match collapse).
//  · p2 (topical) → a coherent set of strong in-domain hits (no hint).
//  · p3 (structural) → cross-domain moderate matches.
function fixture(mode: RetrievalMode): Result[] {
  if (mode === "p2") {
    return [
      mk({ id: 1, field: "immunology",   score: 0.73, year: 2004, title: "Loss of Functional Suppression by Regulatory T Cells in Multiple Sclerosis", mechanism: ["Inhibition"] }),
      mk({ id: 2, field: "neuroscience", score: 0.71, year: 1998, title: "Transplanted Olfactory Ensheathing Cells Remyelinate the Demyelinated Spinal Cord", mechanism: ["Adaptation"], crossDomain: true }),
      mk({ id: 3, field: "neuroscience", score: 0.68, year: 2008, title: "Activated Macrophages Induce Retraction of Dystrophic Axons in the CNS", mechanism: ["Decay"], crossDomain: true }),
      mk({ id: 4, field: "biology",      score: 0.61, year: 2011, title: "Myelin-Associated Glycoprotein and Axon Regeneration", mechanism: ["Inhibition"], crossDomain: true }),
      mk({ id: 5, field: "immunology",   score: 0.58, year: 2006, title: "IL-17 in Experimental Autoimmune Encephalomyelitis", mechanism: ["Amplification"] }),
      mk({ id: 6, field: "neuroscience", score: 0.52, year: 2001, title: "Cerebellar Inhibitory Synaptic Currents and Myelination", mechanism: ["Decay"], crossDomain: true }),
    ];
  }
  if (mode === "p3") {
    // 2026-08-22: rebuilt so the structural lens exercises the UI honestly.
    // Previously every row inherited mk()'s single default whyMatched string, so
    // five results rendered five identical analogy sentences — and because every
    // row was crossDomain, the Field Bridge card had no query-field anchor and
    // rendered a bare arrow. Now: one same-field anchor plus four cross-domain
    // bridges, each with its own analogy text. Same shape a real structural
    // query returns.
    return [
      mk({
        id: 10, field: "ecology", score: 0.58, year: 2002,
        title: "Cascading Loss of Function in Coupled Ecological Networks",
        mechanism: ["Network effect"],
        whyMatched: "Removing a hub species propagates loss along trophic links until the network fragments.",
        neutralInput: "removal of a highly connected node",
        neutralOutput: "fragmentation of the remaining network",
        systemDynamics: "network_propagation",
        structuralPrinciple: "loss propagates along topology, not distance",
      }),
      mk({
        id: 11, field: "epidemiology", score: 0.55, year: 2013,
        title: "Illness Spread on Social Networks: Transmission and Control",
        mechanism: ["Network effect"], crossDomain: true,
        whyMatched: "Infection spreads along contact topology, so the same hub nodes that carry a trophic cascade carry an outbreak.",
        neutralInput: "introduction at a high-degree node",
        neutralOutput: "system-wide propagation before any local threshold is reached",
        systemDynamics: "network_propagation",
        structuralPrinciple: "topology, not proximity, sets the spread path",
      }),
      mk({
        id: 12, field: "psycholinguistics", score: 0.51, year: 1996,
        title: "Lexical\u2013Semantic Degradation in Patients with Hemisphere Lesions",
        mechanism: ["Decay"], crossDomain: true,
        whyMatched: "Losing a semantic hub degrades retrieval of everything linked to it \u2014 the same connectivity-driven collapse, in a lexical network.",
        neutralInput: "damage to a densely connected element",
        neutralOutput: "graded loss across dependent elements",
        systemDynamics: "network_propagation",
        structuralPrinciple: "dependents fail with the node they depend on",
      }),
      mk({
        id: 13, field: "materials_science", score: 0.47, year: 2009,
        title: "Progressive Structural Degradation of Networked Composites",
        mechanism: ["Threshold effect"], crossDomain: true,
        whyMatched: "Load sheds from a failed fibre onto its neighbours until the surviving network cannot carry it \u2014 cascade by redistribution.",
        neutralInput: "local element failure under load",
        neutralOutput: "redistribution until the remaining network fails",
        systemDynamics: "hierarchical_load_distribution",
        structuralPrinciple: "each failure raises the load on what remains",
      }),
      mk({
        id: 14, field: "social_dynamics", score: 0.45, year: 2007,
        title: "Complex Systems Analysis of Cascading Blackouts",
        mechanism: ["Threshold effect", "Network effect"], crossDomain: true,
        whyMatched: "A tripped line pushes current onto adjacent lines until they trip in turn \u2014 the trophic cascade's structure on a power grid.",
        neutralInput: "single component trip under load",
        neutralOutput: "sequential failure of coupled components",
        systemDynamics: "cascading_amplification",
        structuralPrinciple: "redistribution drives the next failure",
      }),
    ];
  }
  // fused: strong top + weak tail
  return [
    mk({ id: 21, field: "immunology",            score: 0.72, year: 1997, title: "Selective Suppression of Interleukin-12 after Macrophage Receptor Ligation", mechanism: ["Threshold gating", "Inhibition"] }),
    mk({ id: 22, field: "ecology",               score: 0.43, year: 2015, title: "Structure and Function of the Global Ocean Microbiome", mechanism: ["Selection"], crossDomain: true }),
    mk({ id: 23, field: "geophysics",            score: 0.42, year: 1995, title: "Ground-Water Radon Anomaly Before the Kobe Earthquake", mechanism: ["Amplification", "Threshold effect"], crossDomain: true }),
    mk({ id: 24, field: "geophysics",            score: 0.41, year: 2003, title: "Prestress State and Rupture Velocity in Dynamic Fault Branching", mechanism: ["Amplification"], crossDomain: true }),
    mk({ id: 25, field: "mechanical_engineering", score: 0.40, year: 2009, title: "A Transient Mixed Elastohydrodynamic Lubrication Model for Spur Gears", mechanism: ["Amplification"], crossDomain: true }),
    mk({ id: 26, field: "social_dynamics",       score: 0.39, year: 2002, title: "A Simple Model of Global Cascades on Random Networks", mechanism: ["Network effect", "Threshold effect"], crossDomain: true }),
    mk({ id: 27, field: "social_dynamics",       score: 0.38, year: 2007, title: "Complex Systems Analysis of Cascading Blackouts", mechanism: ["Threshold effect"], crossDomain: true }),
    mk({ id: 28, field: "finance",               score: 0.37, year: 2005, title: "Liquidity Risk and Contagion", mechanism: ["Network effect", "Threshold effect"], crossDomain: true }),
  ];
}

// Simulate network latency so the cache-MISS switch state (skeleton + insights
// dim) is actually observable; cache hits in the page never call this.
export function mockSearch(_query: string, mode: RetrievalMode, topK: number): Promise<SearchResponse> {
  const results = fixture(mode).slice(0, topK);
  return new Promise(resolve =>
    setTimeout(() => resolve({
      results,
      interpretation: "Mock interpretation of the query for local UI verification.",
      family: "threshold_driven_failure",
      familyForced: false,
      termExpansions: [{ term: "CNS", expansion: "central nervous system" }],
    }), 600),
  );
}
