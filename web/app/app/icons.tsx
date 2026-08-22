// Small inline SVG icon set (Lucide-style) replacing the glyph/emoji characters
// that were used as UI icons (▾ ✓ × → ⋮ ⚐ ⚑). Each renders at 1em and inherits
// currentColor, so it drops in exactly where a text glyph sat and picks up the
// same size/color from its container. (2026-07-12, UX overhaul §I)
import React from "react";

type IconProps = { className?: string; strokeWidth?: number };

const base = (extra?: React.CSSProperties): React.CSSProperties => ({
  display: "inline-block",
  width: "1em",
  height: "1em",
  verticalAlign: "-0.125em",
  flexShrink: 0,
  ...extra,
});

function Svg({
  children, className, strokeWidth = 2, fill = "none",
}: IconProps & { children: React.ReactNode; fill?: string }) {
  return (
    <svg
      className={className}
      style={base()}
      viewBox="0 0 24 24"
      fill={fill}
      stroke={fill === "none" ? "currentColor" : "none"}
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  );
}

export const IconChevronDown = (p: IconProps) => (
  <Svg {...p}><path d="m6 9 6 6 6-6" /></Svg>
);

export const IconCheck = (p: IconProps) => (
  <Svg {...p}><path d="M20 6 9 17l-5-5" /></Svg>
);

export const IconX = (p: IconProps) => (
  <Svg {...p}><path d="M18 6 6 18M6 6l12 12" /></Svg>
);

export const IconArrowRight = (p: IconProps) => (
  <Svg {...p}><path d="M5 12h14M13 6l6 6-6 6" /></Svg>
);

export const IconMore = (p: IconProps) => (
  <Svg {...p} fill="currentColor" strokeWidth={0}>
    <circle cx="12" cy="5" r="1.6" />
    <circle cx="12" cy="12" r="1.6" />
    <circle cx="12" cy="19" r="1.6" />
  </Svg>
);

export const IconFlag = ({ filled, ...p }: IconProps & { filled?: boolean }) => (
  <Svg {...p} fill={filled ? "currentColor" : "none"}>
    <path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z" />
    <line x1="4" x2="4" y1="22" y2="15" />
  </Svg>
);
