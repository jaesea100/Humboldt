"use client";

import { useEffect, useRef } from "react";
import styles from "./GlyphWordmark.module.css";

// Same "living text" motion as the home page hero (Hero/HCanvas.tsx): each
// grid cell samples a text mask at a position that drifts over time via
// fractal (Perlin) noise, so the word's edges gently ripple rather than
// sitting static, plus a constant low-rate shuffle of individual characters
// for scintillation. Ported rather than imported because HCanvas is built
// around its own dual-text greeting/toggle logic this component doesn't need.

function fade(t: number) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}
function lerp(a: number, b: number, t: number) {
  return a + t * (b - a);
}
function grad(h: number, x: number, y: number) {
  const u = h < 2 ? x : y;
  const v = h < 2 ? y : x;
  return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

const PERM: number[] = [];
(function () {
  const s = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [s[i], s[j]] = [s[j], s[i]];
  }
  for (let i = 0; i < 512; i++) PERM[i] = s[i & 255];
})();

function noise2(x: number, y: number): number {
  const xi = Math.floor(x) & 255;
  const yi = Math.floor(y) & 255;
  const xf = x - Math.floor(x);
  const yf = y - Math.floor(y);
  const u = fade(xf);
  const v = fade(yf);
  const aa = PERM[PERM[xi] + yi];
  const ab = PERM[PERM[xi] + yi + 1];
  const ba = PERM[PERM[xi + 1] + yi];
  const bb = PERM[PERM[xi + 1] + yi + 1];
  return lerp(
    lerp(grad(aa, xf, yf), grad(ba, xf - 1, yf), u),
    lerp(grad(ab, xf, yf - 1), grad(bb, xf - 1, yf - 1), u),
    v
  );
}

function fbm(x: number, y: number, oct = 4): number {
  let v = 0, a = 0.5, f = 1;
  for (let i = 0; i < oct; i++) {
    v += noise2(x * f, y * f) * a;
    a *= 0.5;
    f *= 2.1;
  }
  return v;
}

// A fully random mix of math/greek/alphanumeric glyphs (varied stroke weight,
// varied visual size) looks like scattered noise once each cell only gets one
// character — there's no shared "ink" for the eye to connect between cells, so
// the correctly-traced letterform stops reading as a word. Weighting heavily
// toward a few uniform, dense characters keeps that continuity; the rare
// accent symbol still gives the glyph texture without breaking legibility.
const SOLID_CHARS = "#%@8&";
const ACCENT_CHARS =
  "∇∂∫∑Δλ≈≡∞→←↑↓×÷±√∴∀∃∈∉⊂⊃∪∩φψωαβγδεζθμνξπρστυχ";
function randomGlyph(): string {
  const set = Math.random() < 0.82 ? SOLID_CHARS : ACCENT_CHARS;
  return set[Math.floor(Math.random() * set.length)];
}
const FRAME_INTERVAL = 1000 / 30;
const SHUFFLE_MS = 60;

export default function GlyphWordmark({
  text,
  ink = "#ecdcbe",
  cell = 11,
  // Bold sans mask font — only used to build the invisible hit-test silhouette,
  // never rendered. A thin serif (e.g. Old Standard TT) has hairline strokes
  // that fall through this coarse a sampling grid once the noise warp moves the
  // sample point off the stroke, which reads as scattered noise instead of the
  // word. A heavy, uniform-stroke face survives the same warp reliably.
  fontFamily = '"Inter", Arial, sans-serif',
}: {
  text: string;
  ink?: string;
  /** Glyph grid pitch in px. Smaller = finer detail. */
  cell?: number;
  fontFamily?: string;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const CELL = cell;
    // Sized to fit within its own cell — no overlap into neighbors, each
    // glyph keeps its own space.
    const CHAR_SIZE = cell * 0.92;

    let mask: Uint8ClampedArray | null = null;
    let maskW = 0, maskH = 0;
    let grid: string[][] = [];
    let cols = 0, rows = 0;
    let w = 0, h = 0, dpr = 1;
    let rafId = 0;
    let last = 0;

    function buildMask() {
      w = wrap!.clientWidth;
      h = wrap!.clientHeight;
      if (w === 0 || h === 0) return;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = w * dpr;
      canvas!.height = h * dpr;
      canvas!.style.width = `${w}px`;
      canvas!.style.height = `${h}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

      const mc = document.createElement("canvas");
      mc.width = w;
      mc.height = h;
      const mctx = mc.getContext("2d")!;
      mctx.font = `700 100px ${fontFamily}`;
      const w100 = Math.max(1, mctx.measureText(text).width);
      let fs = Math.floor((w * 0.88) / w100 * 100);
      do {
        mctx.font = `700 ${fs}px ${fontFamily}`;
        fs -= 2;
      } while (fs > 8 && mctx.measureText(text).width > w * 0.9);
      mctx.fillStyle = "#000";
      mctx.fillRect(0, 0, w, h);
      mctx.fillStyle = "#fff";
      mctx.textAlign = "center";
      mctx.textBaseline = "middle";
      mctx.fillText(text, w / 2, h / 2);
      mask = mctx.getImageData(0, 0, w, h).data;
      maskW = w;
      maskH = h;

      cols = Math.ceil(w / CELL);
      rows = Math.ceil(h / CELL);
      grid = Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => randomGlyph())
      );
    }

    function hit(px: number, py: number): boolean {
      const x = Math.round(px), y = Math.round(py);
      if (x < 0 || x >= maskW || y < 0 || y >= maskH) return false;
      return mask![(y * maskW + x) * 4] > 128;
    }

    // A single exact-pixel lookup only works when the sample grid is fine
    // enough to land on every stroke. At a coarser cell pitch (bigger,
    // legibly-spaced characters), thin serif strokes/hairlines fall through
    // the gaps between sample points and the word disintegrates into noise.
    // Checking a small cross of nearby points — "inside" if ANY hit — makes
    // the hit-test tolerant of that gap, recovering the letterform.
    function isInside(px: number, py: number): boolean {
      if (!mask) return false;
      const r = CELL * 0.4;
      return (
        hit(px, py) ||
        hit(px + r, py) ||
        hit(px - r, py) ||
        hit(px, py + r) ||
        hit(px, py - r)
      );
    }

    function draw(ts: number, loop: boolean) {
      if (loop) rafId = requestAnimationFrame((t) => draw(t, true));
      if (ts - last < FRAME_INTERVAL) return;
      last = ts;
      if (!w || !h) return;
      const t = ts * 0.0002;

      ctx!.clearRect(0, 0, w, h);
      ctx!.textAlign = "center";
      ctx!.textBaseline = "middle";
      ctx!.font = `500 ${CHAR_SIZE}px "IBM Plex Mono", "Courier New", monospace`;
      ctx!.fillStyle = ink;
      ctx!.globalAlpha = 0.97;

      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const px = col * CELL + CELL / 2;
          const py = row * CELL + CELL / 2;
          const nx = (px / w) * 2.5 + t * 0.1;
          const ny = (py / h) * 2.5 + t * 0.08;
          const warpX = reducedMotion ? 0 : fbm(nx, ny) * 6;
          const warpY = reducedMotion ? 0 : fbm(nx + 4.1, ny + 2.3) * 6;
          if (!isInside(px + warpX, py + warpY)) continue;
          ctx!.fillText(grid[row][col], px, py);
        }
      }
      ctx!.globalAlpha = 1;
    }

    function rebuild() {
      buildMask();
      draw(performance.now(), false);
    }

    rebuild();
    document.fonts?.ready?.then(rebuild);

    const ro = new ResizeObserver(() => rebuild());
    ro.observe(wrap);

    let shuffleTimer: ReturnType<typeof setInterval> | null = null;
    if (!reducedMotion) {
      rafId = requestAnimationFrame((t) => draw(t, true));
      shuffleTimer = setInterval(() => {
        const hits = Math.max(4, Math.floor(cols * rows * 0.02));
        for (let i = 0; i < hits; i++) {
          const r = Math.floor(Math.random() * rows);
          const c = Math.floor(Math.random() * cols);
          if (grid[r]) grid[r][c] = randomGlyph();
        }
      }, SHUFFLE_MS);
    }

    return () => {
      cancelAnimationFrame(rafId);
      if (shuffleTimer) clearInterval(shuffleTimer);
      ro.disconnect();
    };
  }, [text, ink, cell, fontFamily]);

  return (
    <div ref={wrapRef} className={styles.wrap}>
      <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={text} />
    </div>
  );
}
