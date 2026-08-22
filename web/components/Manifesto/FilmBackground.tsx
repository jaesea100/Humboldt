"use client";

import { useEffect, useRef } from "react";
import styles from "./FilmBackground.module.css";

// Projector cadence. We keep the field calm — the character comes from the worn
// frame + vertical gate scratches, not from dense grain.
const FPS = 20;
const INTERVAL = 1000 / FPS;

interface Striation {
  x: number;
  a: number;
  w: number;
  dark: boolean;
}

export default function FilmBackground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let w = 0;
    let h = 0;
    // A small pool of pre-rendered grain frames, cycled during playback —
    // the per-pixel randomization (the expensive part) happens once here at
    // setup/resize, never inside the animation loop.
    let grainFrames: HTMLCanvasElement[] = [];
    let grainIdx = 0;
    let border: HTMLCanvasElement | null = null;
    let striations: Striation[] = [];
    let raf = 0;
    let last = 0;
    let reshuffleAt = 0;

    // ── Worn film-frame border, rendered once per resize (gate wear is stable) ──
    function buildBorder() {
      border = document.createElement("canvas");
      border.width = w;
      border.height = h;
      const b = border.getContext("2d")!;
      const inset = Math.round(Math.min(w, h) * 0.038);

      // (Corner light-leaks removed — they brightened the top/bottom of every
      // viewport and made slides look unevenly lit. Field stays flat/uniform.)

      // Two broken frame lines
      b.strokeStyle = "rgba(208,201,183,0.42)";
      b.lineWidth = 1.4;
      b.strokeRect(inset, inset, w - 2 * inset, h - 2 * inset);
      b.strokeStyle = "rgba(208,201,183,0.16)";
      b.lineWidth = 1;
      b.strokeRect(inset - 6, inset - 6, w - 2 * inset + 12, h - 2 * inset + 12);

      // Distressed vertical scratches inside the left/right margins
      const bandL = inset;
      const bandR = w - inset;
      for (let i = 0; i < 26; i++) {
        const side = Math.random() < 0.5;
        const x = side
          ? Math.random() * inset
          : bandR + Math.random() * (w - bandR);
        b.fillStyle = `rgba(210,203,186,${0.05 + Math.random() * 0.14})`;
        const y0 = Math.random() * h * 0.5;
        b.fillRect(x, y0, Math.random() < 0.5 ? 0.6 : 1, Math.random() * h * 0.5);
      }
      // faint horizontal wear top & bottom
      for (let i = 0; i < 14; i++) {
        const top = Math.random() < 0.5;
        const y = top ? Math.random() * inset : bandR && (h - Math.random() * inset);
        b.fillStyle = `rgba(208,201,183,${0.04 + Math.random() * 0.08})`;
        const x0 = Math.random() * w * 0.6;
        b.fillRect(x0, y as number, Math.random() * w * 0.4, Math.random() < 0.5 ? 0.6 : 1);
      }
      void bandL;

      // Erase random chunks so the frame reads worn/broken, not printed
      b.globalCompositeOperation = "destination-out";
      for (let i = 0; i < 160; i++) {
        const onV = Math.random() < 0.5;
        if (onV) {
          const x = Math.random() < 0.5 ? inset : w - inset;
          b.fillRect(x - 3, Math.random() * h, 6, 4 + Math.random() * 30);
        } else {
          const y = Math.random() < 0.5 ? inset : h - inset;
          b.fillRect(Math.random() * w, y - 3, 4 + Math.random() * 30, 6);
        }
      }
      b.globalCompositeOperation = "source-over";
    }

    function buildStriations() {
      striations = [];
      for (let i = 0; i < 70; i++) {
        striations.push({
          x: Math.random() * w,
          a: 0.014 + Math.random() * 0.035,
          w: 0.5 + Math.random() * 0.7,
          dark: Math.random() < 0.45,
        });
      }
      const strong = 6 + ((Math.random() * 4) | 0);
      for (let i = 0; i < strong; i++) {
        striations.push({
          x: Math.random() * w,
          a: 0.05 + Math.random() * 0.09,
          w: Math.random() < 0.5 ? 0.7 : 1.2,
          dark: Math.random() < 0.5,
        });
      }
    }

    function resize() {
      w = window.innerWidth;
      h = window.innerHeight;
      // Guard against a momentarily-zero viewport (can happen during initial
      // layout in some embedding contexts) — canvas.createImageData throws on
      // a 0 or NaN dimension, and dividing by a zero width below would do
      // exactly that.
      if (w === 0 || h === 0) return;
      canvas!.width = w;
      canvas!.height = h;
      canvas!.style.width = `${w}px`;
      canvas!.style.height = `${h}px`;

      buildGrainFrames();
      buildBorder();
      buildStriations();
    }

    // Renders a handful of noise frames once (the only place per-pixel
    // Math.random() work happens) so the animation loop can just pick and
    // blit one instead of re-randomizing ~270k pixels 20x/sec.
    function buildGrainFrames() {
      const gw = Math.max(1, Math.min(w, 480));
      const gh = Math.max(1, Math.round((gw * h) / w) || 1);
      grainFrames = [];
      for (let f = 0; f < 6; f++) {
        const gc = document.createElement("canvas");
        gc.width = gw;
        gc.height = gh;
        const gctx = gc.getContext("2d")!;
        const img = gctx.createImageData(gw, gh);
        const d = img.data;
        for (let i = 0; i < d.length; i += 4) {
          const v = (100 + Math.random() * 80) | 0;
          d[i] = v;
          d[i + 1] = v;
          d[i + 2] = v;
          d[i + 3] = 255;
        }
        gctx.putImageData(img, 0, 0);
        grainFrames.push(gc);
      }
    }

    function frame(now: number) {
      // If the viewport was 0-sized on the first resize() (seen in some
      // embedding contexts), grainFrames/border never got built and no
      // window "resize" event may ever fire to fix it — retry here instead
      // of drawing from an empty array / null border.
      if (grainFrames.length === 0 || !border) {
        resize();
        if (grainFrames.length === 0 || !border) return;
      }

      // ── Gentle luminance flicker ──
      const r = Math.random();
      let flick = (Math.random() * 2 - 1) * 2.5;
      if (r < 0.06) flick -= Math.random() * 10; // occasional soft dip
      const L = Math.max(6, 12 + flick);

      ctx!.globalCompositeOperation = "source-over";
      ctx!.globalAlpha = 1;
      ctx!.fillStyle = `rgb(${(L * 1.06) | 0}, ${(L * 0.99) | 0}, ${(L * 0.9) | 0})`;
      ctx!.fillRect(0, 0, w, h);

      // ── Faint fine grain, screened — cycle the pre-rendered pool ──
      grainIdx = (grainIdx + 1) % grainFrames.length;
      const wx = (Math.random() * 2 - 1) * 0.6;
      const wy = (Math.random() * 2 - 1) * 0.6;
      ctx!.globalAlpha = 0.035;
      ctx!.globalCompositeOperation = "screen";
      ctx!.imageSmoothingEnabled = true;
      ctx!.drawImage(grainFrames[grainIdx], wx, wy, w + 2, h + 2);

      ctx!.globalCompositeOperation = "source-over";
      ctx!.globalAlpha = 1;

      // ── Vertical gate striations (the dominant texture) ──
      if (now >= reshuffleAt) {
        // subtle life: re-roll a few lines every couple seconds
        for (let k = 0; k < 3; k++) {
          const idx = (Math.random() * striations.length) | 0;
          striations[idx].x = Math.random() * w;
        }
        reshuffleAt = now + 2000;
      }
      for (const s of striations) {
        const jx = s.x + (Math.random() * 2 - 1) * 0.3;
        ctx!.fillStyle = s.dark
          ? `rgba(0,0,0,${s.a})`
          : `rgba(214,208,192,${s.a})`;
        ctx!.fillRect(jx, 0, s.w, h);
      }

      // ── Sparse dust ──
      const specks = Math.random() < 0.4 ? (Math.random() * 3) | 0 : 0;
      for (let i = 0; i < specks; i++) {
        const x = Math.random() * w;
        const y = Math.random() * h;
        const sz = 1 + ((Math.random() * 2) | 0);
        ctx!.fillStyle =
          Math.random() < 0.6
            ? `rgba(230,224,208,${0.12 + Math.random() * 0.22})`
            : `rgba(0,0,0,${0.2 + Math.random() * 0.35})`;
        ctx!.fillRect(x, y, sz, sz);
      }

      // ── Worn frame, with a whisper of opacity flicker ──
      ctx!.globalAlpha = 0.9 + Math.random() * 0.1;
      ctx!.drawImage(border!, 0, 0);
      ctx!.globalAlpha = 1;
    }

    function loop(now: number) {
      raf = requestAnimationFrame(loop);
      if (now - last < INTERVAL) return;
      last = now;
      frame(now);
    }

    resize();
    if (reduced) {
      frame(performance.now());
    } else {
      raf = requestAnimationFrame(loop);
    }

    const onResize = () => resize();
    window.addEventListener("resize", onResize);

    const onVis = () => {
      if (document.hidden) {
        cancelAnimationFrame(raf);
      } else if (!reduced) {
        last = 0;
        raf = requestAnimationFrame(loop);
      }
    };
    document.addEventListener("visibilitychange", onVis);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, []);

  return (
    <div className={styles.wrap} aria-hidden="true">
      <canvas ref={canvasRef} className={styles.canvas} />
      <div className={styles.vignette} />
    </div>
  );
}
