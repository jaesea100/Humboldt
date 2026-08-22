// ---------------------------------------------------------------------------
// Plain-language presentation helpers for Puzzle results.
//
// Single source of truth for two guideline rules that were previously violated
// in the /app view (see APP_VIEW_AUDIT.md Part 2 / Part 4 Phase 2):
//
//   1. Mechanism families must NEVER be shown raw (RESULTS_PRESENTATION.md
//      Part 1). Translate the 10 internal labels to a plain label + tooltip;
//      gracefully prettify anything unrecognized (mechanism_types is freeform).
//   2. Raw similarity scores must NOT appear on cards
//      (UI_UX_GUIDELINES.md Part 3/6). Map a score to a Strong/Good/Moderate/
//      Weak band using the cutoffs in RESULTS_PRESENTATION.md Part 1.
//
// Frontend-only; no backend change required. Keeping this in one module means
// the future filter work (Phase 3) reuses the exact same labels and bands.
//
// VERSION LOG
//   2026-06-13  Created for Phase 2 (plain-language labels + strength bands +
//               plain-language Surprise).
// ---------------------------------------------------------------------------

// The 10 mechanism families (keys exactly match server.py FAMILY_NEUTRAL_PHRASE
// and the pass_3.mechanism_family column) → plain label + one-line tooltip.
// Mirrors RESULTS_PRESENTATION.md Part 1; keep the two in sync.
export const MECHANISM_PLAIN: Record<string, { label: string; tooltip: string }> = {
  threshold_driven_failure: {
    label: "Threshold / Tipping Point",
    tooltip: "Systems that hold steady, then suddenly shift past a critical point",
  },
  cascading_amplification: {
    label: "Cascade / Amplification",
    tooltip: "Small triggers that propagate and grow into large-scale effects",
  },
  adaptive_structural_response: {
    label: "Adaptive Reorganization",
    tooltip: "Systems that physically restructure themselves under stress",
  },
  diffusion_mediated_transport: {
    label: "Diffusion / Spreading",
    tooltip: "Things that move from high to low concentration through a medium",
  },
  energy_dissipation_under_constraint: {
    label: "Constrained Energy Release",
    tooltip: "Energy dissipated gradually within structural limits",
  },
  feedback_controlled_stability: {
    label: "Feedback Stability",
    tooltip: "Systems that use their own output to maintain a target state",
  },
  resource_constrained_optimization: {
    label: "Resource Allocation",
    tooltip: "Limited resources distributed across competing demands",
  },
  oscillatory_equilibrium: {
    label: "Oscillation / Cycling",
    tooltip: "Systems that cycle rather than settle to a fixed value",
  },
  network_propagation: {
    label: "Network Propagation",
    tooltip: "Effects that travel through connected nodes",
  },
  hierarchical_load_distribution: {
    label: "Hierarchical Load",
    tooltip: "Stress passed down through layers of a structure",
  },
};

// Normalize a raw label so "Cascading Amplification", "cascading_amplification",
// and "cascading amplification" all resolve to the same key.
function normalizeKey(raw: string): string {
  return raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
}

// Title-case a freeform/unknown mechanism string so it at least reads as prose
// (e.g. "sustained_resource_depletion" -> "Sustained resource depletion").
// Turn any snake_case/internal token into readable text:
// "threshold_gating" -> "Threshold gating". Safe on full sentences (no
// underscores → unchanged but capitalized). Exported (added 2026-06-13 polish)
// so other label-ish fields (structural_principle, system_dynamics, domains)
// never reach the user with underscores.
export function humanizeLabel(raw: string): string {
  const s = (raw ?? "").trim().replace(/_/g, " ");
  if (!s) return "";
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// Plain-language label for any mechanism string (known family or freeform).
export function mechanismLabel(raw: string): string {
  if (!raw) return "";
  const hit = MECHANISM_PLAIN[normalizeKey(raw)];
  return hit ? hit.label : humanizeLabel(raw);
}

// Tooltip for a mechanism string, or "" when it's an unrecognized freeform tag.
export function mechanismTooltip(raw: string): string {
  if (!raw) return "";
  return MECHANISM_PLAIN[normalizeKey(raw)]?.tooltip ?? "";
}

// ---- Match strength ------------------------------------------------------
// Cutoffs from RESULTS_PRESENTATION.md Part 1 (Similarity Scores table).
export type StrengthLevel = "strong" | "good" | "moderate" | "weak";

export interface Strength {
  level: StrengthLevel;
  label: string; // "Strong" | "Good" | "Moderate" | "Weak"
  filled: number; // 1..4, for a segmented visual indicator
}

export function strengthOf(score: number): Strength {
  if (score >= 0.75) return { level: "strong", label: "Strong", filled: 4 };
  if (score >= 0.55) return { level: "good", label: "Good", filled: 3 };
  if (score >= 0.44) return { level: "moderate", label: "Moderate", filled: 2 };
  return { level: "weak", label: "Weak", filled: 1 };
}

// Shown on the strength indicator so users don't over-filter cross-domain hits
// (RESULTS_PRESENTATION.md L58).
export const STRENGTH_TOOLTIP =
  "Structural-match strength. Cross-domain matches naturally score lower than " +
  "same-field ones — a 'Moderate' cross-field match can matter more than a " +
  "'Strong' same-field one.";

// ---- Corpus depth + routability (2026-06-16) ------------------------------
// Per-family corpus depth (ARCHITECTURE.md §2) and whether the family is
// routable by qnorm (server.py FAMILY_NEUTRAL_PHRASE — feedback & adaptive map
// to None, so forcing them can't re-route the P3 leg). `thin` flags the demo
// soft spots ARCHITECTURE.md §2 names explicitly ("hierarchical, oscillatory,
// diffusion, network"). Used by the live re-route control (which families are
// pinnable) and the honesty banner (when to abstain instead of stretching).
export interface FamilyDepth {
  papers: number;
  domains: number;
  routable: boolean; // has a distinct neutral phrase → can be forced
  thin: boolean;     // a corpus soft spot → be honest about low confidence
}

export const FAMILY_DEPTH: Record<string, FamilyDepth> = {
  threshold_driven_failure:            { papers: 1724, domains: 8, routable: true,  thin: false },
  cascading_amplification:             { papers: 973,  domains: 8, routable: true,  thin: false },
  energy_dissipation_under_constraint: { papers: 819,  domains: 8, routable: true,  thin: false },
  resource_constrained_optimization:   { papers: 739,  domains: 8, routable: true,  thin: false },
  adaptive_structural_response:        { papers: 564,  domains: 8, routable: false, thin: false },
  feedback_controlled_stability:       { papers: 401,  domains: 8, routable: false, thin: false },
  network_propagation:                 { papers: 252,  domains: 8, routable: true,  thin: true  },
  diffusion_mediated_transport:        { papers: 120,  domains: 8, routable: true,  thin: true  },
  hierarchical_load_distribution:      { papers: 54,   domains: 3, routable: true,  thin: true  },
  oscillatory_equilibrium:             { papers: 40,   domains: 7, routable: true,  thin: true  },
};

// Ordered list of the 10 families (deepest first) for the re-route menu.
export const ALL_FAMILIES = Object.keys(FAMILY_DEPTH);

export function familyDepth(raw: string): FamilyDepth | null {
  if (!raw) return null;
  return FAMILY_DEPTH[normalizeKey(raw)] ?? null;
}

// ---- Cross-domain confidence assessment (2026-06-16) ----------------------
// The honesty requirement: for thin corners (hierarchical_load 54/3, oscillatory
// 40/7, plus diffusion/network) the tool should say "no confident cross-domain
// match here" rather than dress up a stretched one. A credible "I don't know"
// is worth more than an answer that's always confident.
//
// We assess from data the frontend already has — no extra backend call:
//   * how many cross-domain results came back, and the best of their scores;
//   * the routed family's corpus depth.
// 0.55 is the "Good" boundary in strengthOf(); below it a thin-family cross
// match is a weak lead, not an analogy.
export type ConfidenceTone = "ok" | "caution" | "abstain";

export interface ConfidenceAssessment {
  tone: ConfidenceTone;
  title: string;
  detail: string;
}

export function assessCrossDomainConfidence(args: {
  family: string | null;
  crossCount: number;
  bestCrossScore: number;
  crossDomains: number;
}): ConfidenceAssessment | null {
  const { family, crossCount, bestCrossScore, crossDomains } = args;
  const depth = family ? familyDepth(family) : null;
  const famLabel = family ? mechanismLabel(family) : "this mechanism";
  const depthNote = depth
    ? `${famLabel} is a thin corner of the corpus (${depth.papers} papers across ${depth.domains} domain${depth.domains === 1 ? "" : "s"}).`
    : "";

  // No cross-domain hits at all → don't pretend there's a bridge.
  if (crossCount === 0) {
    return {
      tone: "abstain",
      title: "No cross-domain match for this query",
      detail:
        "Every result here is from the same field as your query. " +
        (depthNote ? depthNote + " " : "") +
        "Treat these as same-field neighbors, not analogies.",
    };
  }

  // Thin family + weak best cross match → abstain credibly rather than stretch.
  if (depth?.thin && bestCrossScore < 0.55) {
    return {
      tone: "abstain",
      title: "No confident cross-domain match here",
      detail:
        depthNote +
        ` The strongest cross-field match is only ${strengthOf(bestCrossScore).label.toLowerCase()} ` +
        `(${bestCrossScore.toFixed(2)}). These are weak leads — read the abstracts before trusting any analogy.`,
    };
  }

  // Thin family — but only flag a caution when the result set is ALSO thin in
  // practice. If this query happened to surface abundant, strong, diverse
  // cross-field matches, the data speaks for itself: warning about corpus
  // scarcity then reads as crying wolf and trains users to ignore the banner on
  // the corners that actually warrant it. "Abundant" = several hits, spread over
  // several domains, with at least one clearing the "Good" bar.
  if (depth?.thin) {
    const abundant = crossCount >= 5 && crossDomains >= 3 && bestCrossScore >= 0.55;
    if (abundant) return null;
    return {
      tone: "caution",
      title: "Thin region of the corpus",
      detail:
        depthNote +
        ` Only ${crossCount} cross-field result${crossCount === 1 ? "" : "s"}` +
        `${crossDomains > 0 ? ` across ${crossDomains} domain${crossDomains === 1 ? "" : "s"}` : ""}` +
        ` came back${bestCrossScore < 0.55 ? ", and the best is below a Good match" : ""}; ` +
        "verify each against its abstract rather than the match label.",
    };
  }

  return null;
}

// ---- Surprise: REMOVED 2026-06-13 -----------------------------------------
// The "Unexpectedness" metric was dropped. It was derived from P3−P2, which is
// degenerate for the cross-domain case it was meant to highlight: those results
// are P3-only (P2 = 0), so P3−P2 has no spread and the band couldn't
// differentiate (saturated to "High", then "Notable" everywhere after
// normalization). A meaningful surprise signal needs a corpus-wide baseline and
// belongs in the backend; until then we don't show a misleading one.
