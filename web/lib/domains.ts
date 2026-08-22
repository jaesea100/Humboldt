// ---------------------------------------------------------------------------
// Domain color assignment (Phase 4).
//
// UI_UX_GUIDELINES.md Part 6: "Each domain in the corpus gets a fixed color …
// consistent across all views and sessions." The corpus domains aren't known
// at build time, so we map a domain string deterministically onto a fixed
// palette via a stable hash. Same domain → same color every render/session,
// without hardcoding a domain list. This is also the prerequisite for the
// (deferred) graph view, which must use the SAME colors.
//
// Palette is intentionally muted (works on the light results surface) and
// distinct in hue. Strength/cross-domain are encoded elsewhere by weight/badge,
// so color here only ever means "which domain".
//
// VERSION LOG
//   2026-06-13  Created for Phase 4 (domain color tokens + helper).
// ---------------------------------------------------------------------------

// Keep in sync with the --domain-c* custom properties in styles/globals.css.
export const DOMAIN_PALETTE = [
  "#3F6FB0", // blue
  "#C77D3A", // amber
  "#3E8E7E", // teal
  "#A24E6B", // mauve
  "#6B6FB0", // indigo
  "#7A9A3C", // olive
  "#B0553F", // rust
  "#4E7CA2", // steel
  "#9A6BB0", // violet
  "#3E8E5A", // green
] as const;

// Stable string hash (FNV-1a-ish). Deterministic across sessions.
function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// Deterministic color for a domain. Empty/unknown → a neutral grey so it never
// reads as a "real" domain color.
export function domainColor(domain: string): string {
  if (!domain || !domain.trim()) return "#9AA0A6";
  return DOMAIN_PALETTE[hashString(domain.trim().toLowerCase()) % DOMAIN_PALETTE.length];
}

// Explicit overrides for keys the generic snake_case->Title Case humanizer gets
// wrong (acronyms). Added 2026-07-08 when "ai_ml" (-> "Ai Ml") landed as a new
// corpus domain. Keyed on the lowercased, trimmed raw domain string.
const LABEL_OVERRIDES: Record<string, string> = {
  ai_ml: "AI/ML",
};

// Display label for a domain (added 2026-06-13 polish). The corpus stores
// domains as snake_case keys (e.g. "social_dynamics", "economics_finance");
// UI_UX_GUIDELINES.md Part 6 says show the plain field name. We humanize for
// display only — the raw key is still used for color, filtering, and React keys.
export function domainLabel(domain: string): string {
  const key = (domain ?? "").trim().toLowerCase();
  if (!key) return "";
  if (LABEL_OVERRIDES[key]) return LABEL_OVERRIDES[key];
  const s = key.replace(/_/g, " ");
  // Title-case each word so "economics finance" -> "Economics Finance".
  return s.replace(/\b\w/g, c => c.toUpperCase());
}
