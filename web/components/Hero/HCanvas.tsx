"use client";

import { useEffect, useRef } from "react";
import styles from "./HCanvas.module.css";

// ─── Perlin noise ─────────────────────────────────────────────────────────────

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

// ─── Character sets ───────────────────────────────────────────────────────────

const LINE_SET =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" +
  "0123456789∇∂∫∑Δλ≈≡∞→←↑↓×÷±√∴∀∃∈∉⊂⊃∪∩φψωαβγδεζθμνξπρστυχ";

const RANDOM_SET = "·•◦∙∘⋅,.:;_—~";

// ─── Constants ────────────────────────────────────────────────────────────────

const CELL = 10;
const CHAR_SIZE = 13;
const FRAME_INTERVAL = 1000 / 30;
const FADE_SPEED  = 1 / 22;  // ~0.73 s per fade phase at 30 fps
const HOLD_FRAMES = 8;        // ~0.27 s of pure black between the two texts

// ─── Component ────────────────────────────────────────────────────────────────

export default function HCanvas({
  charColor,
  outsideAlpha = 0.035,
  greetingText,
  onToggle,
  interactive = true,
}: {
  charColor?: string;
  outsideAlpha?: number;
  greetingText?: string;
  onToggle?: (showing: boolean) => void;
  interactive?: boolean;
}) {
  const canvasRef      = useRef<HTMLCanvasElement>(null);
  const frameRef       = useRef<number>(0);
  const lastFrameRef   = useRef<number>(0);

  const maskRef        = useRef<Uint8ClampedArray | null>(null);
  const maskWRef       = useRef(0);
  const maskHRef       = useRef(0);
  const greetMaskRef   = useRef<Uint8ClampedArray | null>(null);

  const insideGridRef  = useRef<string[][]>([]);
  const outsideGridRef = useRef<string[][]>([]);
  const greetGridRef   = useRef<string[][]>([]);

  const colsRef        = useRef(0);
  const rowsRef        = useRef(0);
  const canvasWRef     = useRef(0);
  const canvasHRef     = useRef(0);

  const eraseRef       = useRef<{ cx: number; cy: number; t: number } | null>(null);
  const hoverRef       = useRef<{ cx: number; cy: number } | null>(null);

  const greetOutRef     = useRef(0);     // 0→1: Humboldt fading out
  const greetInRef      = useRef(0);     // 0→1: greeting fading in
  const greetHoldRef    = useRef(0);     // frames spent at full black
  const greetShowingRef = useRef(false); // toggled on each click

  const greetingTextRef = useRef(greetingText);
  const onToggleRef     = useRef(onToggle);
  greetingTextRef.current = greetingText;
  onToggleRef.current     = onToggle;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // ── Humboldt mask ──────────────────────────────────────────────────────
    function buildMask(viewW: number, viewH: number) {
      const mc = document.createElement("canvas");
      mc.width = viewW; mc.height = viewH;
      const mctx = mc.getContext("2d")!;
      mctx.font = `bold 100px "Libre Baskerville", serif`;
      const w100 = mctx.measureText("Humboldt").width;
      const fontSize = Math.floor((viewW * 0.96) / w100 * 100);
      mctx.font = `bold ${fontSize}px "Libre Baskerville", serif`;
      const metrics = mctx.measureText("Humboldt");
      const textHalf = (metrics.actualBoundingBoxAscent + metrics.actualBoundingBoxDescent) / 2;
      const centerY = viewH * 0.58 - textHalf;
      mctx.fillStyle = "#000"; mctx.fillRect(0, 0, viewW, viewH);
      mctx.fillStyle = "#fff";
      mctx.textAlign = "center"; mctx.textBaseline = "middle";
      mctx.fillText("Humboldt", viewW / 2, centerY);
      maskRef.current = mctx.getImageData(0, 0, viewW, viewH).data;
      maskWRef.current = viewW; maskHRef.current = viewH;
      document.documentElement.style.setProperty("--humboldt-text-bottom", `${Math.round(viewH * 0.58)}px`);
    }

    // ── Greeting mask — two lines, co-located with Humboldt ──────────────────
    function buildGreetingMask(viewW: number, viewH: number, text: string) {
      const lines = text.split("\n").filter(Boolean);
      const mc = document.createElement("canvas");
      mc.width = viewW; mc.height = viewH;
      const mctx = mc.getContext("2d")!;

      // Scale so longest line fills 90 % of width
      mctx.font = `bold 100px "Libre Baskerville", serif`;
      const longest = lines.reduce((a, b) =>
        mctx.measureText(a).width >= mctx.measureText(b).width ? a : b
      );
      const w100 = Math.max(1, mctx.measureText(longest).width);
      const fontSize = Math.floor((viewW * 0.90) / w100 * 100);

      mctx.font = `bold ${fontSize}px "Libre Baskerville", serif`;
      mctx.textBaseline = "middle";
      mctx.textAlign = "center";

      const m = mctx.measureText(lines[0]);
      const lineH = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent;
      const lineGap = lineH * 0.25;
      const totalH = lineH * lines.length + lineGap * (lines.length - 1);

      // Mirror Humboldt's vertical anchor so the block sits in the same region
      const blockTop = viewH * 0.58 - totalH;

      mctx.fillStyle = "#000"; mctx.fillRect(0, 0, viewW, viewH);
      mctx.fillStyle = "#fff";
      lines.forEach((line, i) => {
        // textBaseline="middle" so y is the visual vertical center of each line
        const lineCenterY = blockTop + i * (lineH + lineGap) + lineH / 2;
        mctx.fillText(line, viewW / 2, lineCenterY);
      });

      greetMaskRef.current = mctx.getImageData(0, 0, viewW, viewH).data;
      document.documentElement.style.setProperty(
        "--greeting-text-bottom",
        `${Math.round(blockTop + totalH)}px`
      );
    }

    function isInsideWord(px: number, py: number): boolean {
      if (!maskRef.current) return false;
      const x = Math.round(px), y = Math.round(py);
      const w = maskWRef.current, h = maskHRef.current;
      if (x < 0 || x >= w || y < 0 || y >= h) return false;
      return maskRef.current[(y * w + x) * 4] > 128;
    }

    function isInsideGreeting(px: number, py: number): boolean {
      if (!greetMaskRef.current) return false;
      const x = Math.round(px), y = Math.round(py);
      const w = maskWRef.current, h = maskHRef.current;
      if (x < 0 || x >= w || y < 0 || y >= h) return false;
      // Lower threshold (vs 128 for Humboldt) to capture anti-aliased edge pixels
      return greetMaskRef.current[(y * w + x) * 4] > 60;
    }

    function initGrids(cols: number, rows: number) {
      insideGridRef.current = Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => LINE_SET[Math.floor(Math.random() * LINE_SET.length)])
      );
      outsideGridRef.current = Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => RANDOM_SET[Math.floor(Math.random() * RANDOM_SET.length)])
      );
      greetGridRef.current = Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => LINE_SET[Math.floor(Math.random() * LINE_SET.length)])
      );
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio, 2);
      const hero = canvas!.parentElement as HTMLElement | null;
      const w = hero ? hero.clientWidth : window.innerWidth;
      const h = hero ? hero.clientHeight : window.innerHeight;
      canvasWRef.current = w; canvasHRef.current = h;
      canvas!.style.cssText = "position:absolute;top:0;left:0;width:100%;height:100%";
      canvas!.width = w * dpr; canvas!.height = h * dpr;
      ctx!.scale(dpr, dpr);
      const cols = Math.ceil(w / CELL);
      const rows = Math.ceil(h / CELL);
      colsRef.current = cols; rowsRef.current = rows;
      initGrids(cols, rows);
      buildMask(w, h);
      if (greetingTextRef.current) buildGreetingMask(w, h, greetingTextRef.current);
    }

    // ── Draw loop ──────────────────────────────────────────────────────────
    function draw(ts: number) {
      frameRef.current = requestAnimationFrame(draw);
      const elapsed = ts - lastFrameRef.current;
      if (elapsed < FRAME_INTERVAL) return;
      lastFrameRef.current = ts - (elapsed % FRAME_INTERVAL);
      if (!canvas || !ctx) return;
      const w = canvasWRef.current, h = canvasHRef.current;
      if (!w || !h) return;
      const t = ts * 0.0002;

      // Two-phase dip-to-black transition
      const showing = greetShowingRef.current && !!greetMaskRef.current;
      if (showing) {
        if (greetOutRef.current < 1) {
          greetOutRef.current = Math.min(1, greetOutRef.current + FADE_SPEED);
          greetHoldRef.current = 0;
        } else if (greetHoldRef.current < HOLD_FRAMES) {
          greetHoldRef.current++;
        } else {
          greetInRef.current = Math.min(1, greetInRef.current + FADE_SPEED);
        }
      } else {
        if (greetInRef.current > 0) {
          greetInRef.current = Math.max(0, greetInRef.current - FADE_SPEED);
          greetHoldRef.current = 0;
        } else if (greetHoldRef.current < HOLD_FRAMES) {
          greetHoldRef.current++;
        } else {
          greetOutRef.current = Math.max(0, greetOutRef.current - FADE_SPEED);
        }
      }
      const hAlpha0 = 0.62 * (1 - greetOutRef.current);
      const gAlpha0 = 0.88 * greetInRef.current;

      ctx.clearRect(0, 0, w, h);
      const cols = colsRef.current, rows = rowsRef.current;
      const erase = eraseRef.current;
      const hover = hoverRef.current;

      ctx.textBaseline = "middle";
      ctx.textAlign = "center";
      ctx.font = `${CHAR_SIZE}px var(--font-mono, "IBM Plex Mono", monospace)`;

      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const px = col * CELL + CELL / 2;
          const py = row * CELL + CELL / 2;

          const nx = (px / w) * 2.5 + t * 0.1;
          const ny = (py / h) * 2.5 + t * 0.08;
          const warpX = fbm(nx, ny) * 9;
          const warpY = fbm(nx + 4.1, ny + 2.3) * 9;

          const insideH = isInsideWord(px + warpX, py + warpY);

          let alpha: number;
          let char: string;

          if (hAlpha0 > 0.619 && gAlpha0 < 0.002) {
            // ── Pure Humboldt fast path ──
            if (insideH) {
              alpha = 0.62;
              char = insideGridRef.current[row]?.[col] ?? "";

              if (hover) {
                const hdx = px - hover.cx, hdy = py - hover.cy;
                const hdist = Math.sqrt(hdx * hdx + hdy * hdy);
                if (hdist < CELL * 12) {
                  const s = 1 - hdist / (CELL * 12);
                  alpha = Math.min(0.82, alpha + s * s * 0.56);
                }
              }

              if (erase) {
                const age = (Date.now() - erase.t) / 900;
                if (age < 1) {
                  const dx = px - erase.cx, dy = py - erase.cy;
                  const dist = Math.sqrt(dx * dx + dy * dy);
                  if (dist < CELL * 10) {
                    const s = 1 - dist / (CELL * 10);
                    const rec = Math.pow(age, 0.6);
                    alpha *= rec + (1 - rec) * (1 - s);
                  }
                }
              }
            } else {
              alpha = outsideAlpha;
              char = outsideGridRef.current[row]?.[col] ?? "";
            }

          } else {
            // ── Dip-to-black: each text fades independently, never both visible ──
            // Use minimal warp for greeting — full 9px warp destroys thin strokes
            const insideG = isInsideGreeting(px + warpX * 0.15, py + warpY * 0.15);

            const hA = insideH ? hAlpha0 : 0;
            const gA = insideG ? gAlpha0 : 0;

            // Always render whichever text is currently brighter — fixes overlap cells
            // going dark when both masks cover the same region
            if (gA >= hA && gA > 0.001) {
              alpha = gA; char = greetGridRef.current[row]?.[col] ?? "";
              // Hover brighten — same ripple as Humboldt
              if (hover) {
                const hdx = px - hover.cx, hdy = py - hover.cy;
                const hdist = Math.sqrt(hdx * hdx + hdy * hdy);
                if (hdist < CELL * 12) {
                  const s = 1 - hdist / (CELL * 12);
                  alpha = Math.min(1.0, alpha + s * s * 0.56);
                }
              }
              // Temporal erase trail — same recovery as Humboldt
              if (erase) {
                const age = (Date.now() - erase.t) / 900;
                if (age < 1) {
                  const dx = px - erase.cx, dy = py - erase.cy;
                  const dist = Math.sqrt(dx * dx + dy * dy);
                  if (dist < CELL * 10) {
                    const s = 1 - dist / (CELL * 10);
                    const rec = Math.pow(age, 0.6);
                    alpha *= rec + (1 - rec) * (1 - s);
                  }
                }
              }
            } else if (hA > 0.001) {
              alpha = hA; char = insideGridRef.current[row]?.[col] ?? "";
            } else {
              alpha = outsideAlpha; char = outsideGridRef.current[row]?.[col] ?? "";
            }
          }

          if (alpha < 0.004 || !char) continue;
          ctx.fillStyle = `rgba(${charColor ?? "42,32,24"}, ${alpha.toFixed(3)})`;
          ctx.fillText(char, px, py);
        }
      }
    }

    // ── Shuffle char grids to keep them alive ──────────────────────────────
    const shuffleTimer = setInterval(() => {
      const cols = colsRef.current, rows = rowsRef.current;
      if (!rows || !cols) return;
      for (let i = 0; i < 60; i++) {
        const r = Math.floor(Math.random() * rows);
        const c = Math.floor(Math.random() * cols);
        if (insideGridRef.current[r])
          insideGridRef.current[r][c] = LINE_SET[Math.floor(Math.random() * LINE_SET.length)];
        if (greetGridRef.current[r])
          greetGridRef.current[r][c] = LINE_SET[Math.floor(Math.random() * LINE_SET.length)];
      }
    }, 12);

    // ── Mouse ──────────────────────────────────────────────────────────────
    function onMouseMove(e: MouseEvent) {
      const rect = canvas!.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      eraseRef.current = { cx, cy, t: Date.now() };
      hoverRef.current = { cx, cy };
    }

    function onClick() {
      greetShowingRef.current = !greetShowingRef.current;
      onToggleRef.current?.(greetShowingRef.current);
    }
    function onMouseLeave() { hoverRef.current = null; }

    // ── Boot ──────────────────────────────────────────────────────────────
    document.fonts.ready.then(() => {
      resize();
      frameRef.current = requestAnimationFrame(draw);
    });

    const ro = new ResizeObserver(() => resize());
    if (canvas.parentElement) ro.observe(canvas.parentElement);
    window.addEventListener("resize", resize);
    canvas.addEventListener("mousemove", onMouseMove);
    canvas.addEventListener("click", onClick);
    canvas.addEventListener("mouseleave", onMouseLeave);

    return () => {
      cancelAnimationFrame(frameRef.current);
      clearInterval(shuffleTimer);
      ro.disconnect();
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("mousemove", onMouseMove);
      canvas.removeEventListener("click", onClick);
      canvas.removeEventListener("mouseleave", onMouseLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className={styles.canvas}
      style={{ pointerEvents: interactive ? "auto" : "none" }}
      aria-hidden="true"
    />
  );
}
