"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./GlyphPortrait.module.css";
import type { PortraitConfig, RigRegion } from "./manifestoData";

// ─── Density ramp: light → dense ink coverage. A cell's darkness picks a
// character AND an opacity, giving continuous tone (not 3 flat tiers) so the
// figure actually resolves into a recognisable face/body.
const RAMP = " .·:-=+*oe%#@";
const FPS = 30;
const FRAME_INTERVAL = 1000 / FPS;
const SHUFFLE_MS = 520;
// Video is a real alpha-cutout source that changes every frame on its own;
// we re-sample it periodically rather than every draw tick to keep the
// per-frame cell → particle rebuild affordable.
const VIDEO_SAMPLE_MS = 1000 / 18;
const VIDEO_ALPHA_CUTOFF = 18; // 0–255; below this = transparent background

type Mode = "video" | "image" | "fallback" | "loading";

interface Particle {
  bx: number;
  by: number;
  u: number;
  v: number;
  idx: number;   // ramp index
  char: string;
  alpha: number;
  region: number;
}

export default function GlyphPortrait({
  config,
  height = "90svh",
  animate = true,
  motion = true,
  cell = 5,
}: {
  config: PortraitConfig;
  height?: number | string;
  animate?: boolean;
  motion?: boolean;
  /** Glyph grid pitch in px. Smaller = finer detail. */
  cell?: number;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const CELL = cell;
    const CHAR_SIZE = cell + 1;
    const usingVideoSrc = !!config.video;

    let particles: Particle[] = [];       // static glyphs → baked into the bitmap
    let movingParticles: Particle[] = []; // rig glyphs → redrawn per frame on top
    let drawnW = 0;
    let mode: Mode = "fallback";
    // Rig glyphs animate only when motion is on and motion isn't reduced; when
    // off they're treated as static (folded into the cached bitmap).
    const animateRig = motion && !reducedMotion;
    let rafId = 0;
    let running = false;
    let last = 0;
    let t = 0;
    let shuffleAt = 0;
    let nextVideoSample = 0;
    let w = 0;
    let h = 0;
    let dpr = 1;

    // Per-particle motion (rig swing/bob) needs a fresh per-frame draw since
    // offsets vary particle-by-particle. Everything else — video content,
    // static images, the idle shimmer — redraws identically between content
    // updates, so it's rendered ONCE into this cached bitmap and then just
    // blitted (a single cheap drawImage) on every animation frame instead of
    // reissuing thousands of fillText calls a frame.
    let bitmap: HTMLCanvasElement | null = null;
    let bitmapCtx: CanvasRenderingContext2D | null = null;

    const img = new Image();
    let imgReady = false;
    let imgFailed = false;

    const video = usingVideoSrc ? document.createElement("video") : null;
    let videoReady = false;
    let videoFailed = false;
    if (video) {
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.preload = "auto";
    }

    // ── Build the particle field from the current source frame ──
    function build() {
      w = wrap!.clientWidth;
      h = wrap!.clientHeight;
      if (w === 0 || h === 0) return;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = w * dpr;
      canvas!.height = h * dpr;
      canvas!.style.width = `${w}px`;
      canvas!.style.height = `${h}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

      if (!bitmap || bitmap.width !== canvas!.width || bitmap.height !== canvas!.height) {
        bitmap = document.createElement("canvas");
        bitmap.width = canvas!.width;
        bitmap.height = canvas!.height;
        bitmapCtx = bitmap.getContext("2d");
        bitmapCtx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      const cols = Math.floor(w / CELL);
      const rows = Math.floor(h / CELL);
      const off = document.createElement("canvas");
      off.width = cols;
      off.height = rows;
      const octx = off.getContext("2d", { alpha: true })!;

      let sx = 0, sy = 0, sw = cols, sh = rows;

      if (usingVideoSrc && videoReady && !videoFailed) {
        mode = "video";
        // Leave the offscreen buffer transparent — do NOT pre-fill white, or
        // compositing the video on top would flatten its alpha to opaque.
        const vw = video!.videoWidth, vh = video!.videoHeight;
        const scale = Math.min(cols / vw, rows / vh);
        sw = vw * scale;
        sh = vh * scale;
        sx = (cols - sw) / 2;
        sy = (rows - sh) / 2;
        octx.drawImage(video!, sx, sy, sw, sh);
      } else if (imgReady && !imgFailed) {
        mode = "image";
        octx.fillStyle = "#ffffff";
        octx.fillRect(0, 0, cols, rows);
        const fit = config.fit ?? "contain";
        const base =
          fit === "cover" ? Math.max(cols / img.width, rows / img.height)
          : fit === "height" ? rows / img.height
          : Math.min(cols / img.width, rows / img.height);
        const scale = base * (config.srcScale ?? 1);
        sw = img.width * scale;
        sh = img.height * scale;
        sx = (cols - sw) * (config.srcAlignX ?? 0.5);
        sy = (rows - sh) * (config.srcAlignY ?? 0.5);
        octx.drawImage(img, sx, sy, sw, sh);
      } else if (usingVideoSrc ? videoFailed && imgFailed : imgFailed) {
        // Genuinely no working source (not just "hasn't loaded yet") — draw
        // the innovator's name as a text placeholder so a broken path is at
        // least visible/debuggable.
        mode = "fallback";
        octx.fillStyle = "#ffffff";
        octx.fillRect(0, 0, cols, rows);
        let fs = Math.floor(rows * 0.4);
        octx.fillStyle = "#000000";
        octx.textAlign = "center";
        octx.textBaseline = "middle";
        do {
          octx.font = `700 ${fs}px Georgia, serif`;
          fs -= 2;
        } while (fs > 8 && octx.measureText(config.fallbackText).width > cols * 0.88);
        octx.fillText(config.fallbackText, cols / 2, rows / 2);
      } else {
        // Still loading (the normal case, briefly, on every mount) — render
        // nothing rather than a name-in-glyphs placeholder that would just
        // flash and get replaced once the real image/video is ready.
        mode = "loading";
      }
      drawnW = sw * CELL;

      particles = [];
      movingParticles = [];

      if (mode === "loading") return;

      const data = octx.getImageData(0, 0, cols, rows).data;
      const dense = config.tiers.dense;
      const cutoff = config.tiers.sparse;
      const span = Math.max(1, cutoff - dense);
      const lastIdx = RAMP.length - 1;

      const MASK_FEATHER = 0.014; // normalized units — soft falloff, not a hard edge
      // How far (in normalized u) to pull replacement content from when
      // filling a masked pixel — far enough that the donor column is
      // guaranteed to sit outside every maskRect below.
      const MASK_DONOR_SHIFT = 0.055;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const u0 = (c - sx) / sw;
          const v0 = (r - sy) / sh;
          let maskVis = 1;
          if (config.maskRects) {
            for (const [mx0, my0, mx1, my1] of config.maskRects) {
              // Distance outside the rect (0 = inside/on it). A moving figure
              // passing through this zone fades gently rather than getting a
              // rectangular bite taken out of it.
              const dx = u0 < mx0 ? mx0 - u0 : u0 > mx1 ? u0 - mx1 : 0;
              const dy = v0 < my0 ? my0 - v0 : v0 > my1 ? v0 - my1 : 0;
              const dist = Math.sqrt(dx * dx + dy * dy);
              const vis = Math.min(1, dist / MASK_FEATHER);
              if (vis < maskVis) maskVis = vis;
            }
          }

          const i = (r * cols + c) * 4;
          let pr = data[i], pg = data[i + 1], pb = data[i + 2], pa = data[i + 3];

          if (maskVis < 1) {
            // Content-aware fill: clone from a column just outside the mask
            // (same row, so a walking figure's texture continues instead of
            // leaving a hole) and blend toward it as the feather deepens.
            const donorC = Math.max(0, c - Math.round(MASK_DONOR_SHIFT * cols));
            const di = (r * cols + donorC) * 4;
            pr = pr * maskVis + data[di] * (1 - maskVis);
            pg = pg * maskVis + data[di + 1] * (1 - maskVis);
            pb = pb * maskVis + data[di + 2] * (1 - maskVis);
            pa = pa * maskVis + data[di + 3] * (1 - maskVis);
          }

          const bright = 0.299 * pr + 0.587 * pg + 0.114 * pb;
          let edgeAlpha = 1;

          if (mode === "video") {
            if (pa < VIDEO_ALPHA_CUTOFF) continue; // transparent background
            edgeAlpha = pa / 255; // soft antialiased silhouette edges
          } else if (bright >= cutoff) {
            continue; // image/fallback: brightness-based background cutoff
          }

          const norm = Math.min(1, Math.max(0, (cutoff - bright) / span));
          const effectiveNorm = mode === "video" ? Math.max(norm, 0.35) : norm;
          if (effectiveNorm <= 0.02) continue;
          const idx = Math.max(1, Math.round(effectiveNorm * lastIdx));

          const u = u0, v = v0;
          let region = -1;
          if (mode === "image" && config.rig) {
            for (let ri = 0; ri < config.rig.length; ri++) {
              const [x0, y0, x1, y1] = config.rig[ri].rect;
              if (u >= x0 && u <= x1 && v >= y0 && v <= y1) { region = ri; break; }
            }
          }
          const particle: Particle = {
            bx: c * CELL + CELL / 2,
            by: r * CELL + CELL / 2,
            u, v, idx,
            char: RAMP[idx],
            alpha: (0.5 + 0.5 * effectiveNorm) * edgeAlpha,
            region,
          };
          // Rig glyphs go to the moving set only when we actually animate them;
          // otherwise everything is static and bakes into the cached bitmap.
          if (region >= 0 && animateRig) movingParticles.push(particle);
          else particles.push(particle);
        }
      }
    }

    // The expensive part — one fillText per particle — runs only here, on
    // content updates (video resample / shuffle tick), not on every frame.
    function renderBitmap() {
      if (!bitmapCtx) return;
      bitmapCtx.clearRect(0, 0, w, h);
      bitmapCtx.font = `${CHAR_SIZE}px "IBM Plex Mono", "Courier New", monospace`;
      bitmapCtx.textAlign = "center";
      bitmapCtx.textBaseline = "middle";
      bitmapCtx.fillStyle = config.ink;
      for (const p of particles) {
        bitmapCtx.globalAlpha = p.alpha;
        bitmapCtx.fillText(p.char, p.bx, p.by);
      }
      bitmapCtx.globalAlpha = 1;
    }

    function regionOffset(reg: RigRegion, u: number, v: number, time: number): [number, number] {
      const m = reg.motion;
      const ph = m.phase ?? 0;
      if (m.type === "bob") {
        const s = Math.sin(2 * Math.PI * m.freq * time + ph);
        return [m.dx * s, m.dy * s];
      }
      const theta = (m.ampDeg * Math.PI / 180) * Math.sin(2 * Math.PI * m.freq * time + ph);
      const pxScale = drawnW;
      const dxu = (u - m.pivot[0]) * pxScale;
      const dyv = (v - m.pivot[1]) * pxScale;
      const cos = Math.cos(theta), sin = Math.sin(theta);
      return [dxu * cos - dyv * sin - dxu, dxu * sin + dyv * cos - dyv];
    }

    function draw(time: number) {
      ctx!.clearRect(0, 0, w, h);

      let xShift = 0;
      const doWalk = mode === "image" && config.walk && motion && !reducedMotion;
      if (doWalk) {
        const loopW = w + drawnW;
        const startPos = (w + drawnW) / 2;
        const travel = time * config.walk!.speed;
        const pos = ((travel + startPos) % loopW + loopW) % loopW;
        xShift = pos - drawnW;
      }

      // Static layer: composite the cached bitmap — one drawImage, GPU-cheap.
      if (bitmap) {
        if (doWalk) {
          const loopW = w + drawnW;
          ctx!.drawImage(bitmap, xShift, 0, w, h);
          ctx!.drawImage(bitmap, xShift - loopW, 0, w, h);
          ctx!.drawImage(bitmap, xShift + loopW, 0, w, h);
        } else {
          ctx!.drawImage(bitmap, 0, 0, w, h);
        }
      }

      // Moving layer: only the rig glyphs (e.g. the petting hand), redrawn each
      // frame at their offset. Just a few hundred fillText calls — keeps the
      // scroll smooth while the static thousands stay in the cached bitmap.
      if (animateRig && movingParticles.length) {
        ctx!.font = `${CHAR_SIZE}px "IBM Plex Mono", "Courier New", monospace`;
        ctx!.textAlign = "center";
        ctx!.textBaseline = "middle";
        ctx!.fillStyle = config.ink;
        for (const p of movingParticles) {
          const [ox, oy] = regionOffset(config.rig![p.region], p.u, p.v, time);
          ctx!.globalAlpha = p.alpha;
          ctx!.fillText(p.char, p.bx + ox + xShift, p.by + oy);
        }
        ctx!.globalAlpha = 1;
      }
    }

    function shuffle() {
      // Gentle shimmer: nudge a few glyphs one ramp step without changing tone
      // much. Skipped for video — real footage already varies every pixel.
      if (mode === "video") return;
      for (const p of particles) {
        if (Math.random() < 0.04) {
          const j = p.idx + (Math.random() < 0.5 ? -1 : 1);
          if (j >= 1 && j < RAMP.length) { p.char = RAMP[j]; }
        }
      }
      renderBitmap();
    }

    function loop(now: number) {
      rafId = requestAnimationFrame(loop);
      if (now - last < FRAME_INTERVAL) return;
      t += (now - last) / 1000;
      last = now;

      if (mode === "video" && !reducedMotion && now >= nextVideoSample) {
        build();
        renderBitmap();
        nextVideoSample = now + VIDEO_SAMPLE_MS;
      } else if (now >= shuffleAt) {
        shuffle();
        shuffleAt = now + SHUFFLE_MS;
      }
      draw(t);
    }

    function start() {
      if (running || reducedMotion) return;
      running = true;
      last = performance.now();
      rafId = requestAnimationFrame(loop);
      if (video && videoReady && !videoFailed) video.play().catch(() => {});
    }
    function stop() {
      running = false;
      cancelAnimationFrame(rafId);
      if (video) video.pause();
    }

    function rebuild() { build(); renderBitmap(); draw(t); }

    if (video) {
      video.onloadeddata = () => {
        videoReady = true;
        setFallback(false);
        rebuild();
        if (running && !reducedMotion) video.play().catch(() => {});
      };
      video.onerror = () => {
        videoFailed = true;
        // Fall back to the static photo, if one is configured.
        img.src = config.src;
      };
      video.src = config.video!;
    } else {
      img.onload = () => { imgReady = true; setFallback(false); rebuild(); };
      img.onerror = () => { imgFailed = true; setFallback(true); rebuild(); };
      img.src = config.src;
    }

    // If video fails, this fires and becomes the working fallback source.
    if (usingVideoSrc) {
      img.onload = () => { imgReady = true; setFallback(false); rebuild(); };
      img.onerror = () => { imgFailed = true; setFallback(true); rebuild(); };
    }

    rebuild();

    const ro = new ResizeObserver(() => rebuild());
    ro.observe(wrap);

    const io = new IntersectionObserver(
      ([e]) => { if (e.isIntersecting && animate) start(); else stop(); },
      { threshold: 0.1 }
    );
    io.observe(wrap);

    return () => {
      stop();
      ro.disconnect();
      io.disconnect();
      img.onload = null;
      img.onerror = null;
      if (video) { video.onloadeddata = null; video.onerror = null; video.src = ""; }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [config, height, animate, motion, cell]);

  return (
    <div ref={wrapRef} className={styles.wrap} style={{ height }}>
      <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={config.label} />
      {fallback && (
        <p className={styles.fallbackNote}>
          awaiting archival image — drop <code>{config.src.replace("/manifesto/", "")}</code> into{" "}
          <code>web/public/manifesto/</code>
        </p>
      )}
    </div>
  );
}
