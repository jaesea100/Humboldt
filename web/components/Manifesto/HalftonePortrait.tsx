"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./GlyphPortrait.module.css";
import type { PortraitConfig } from "./manifestoData";

// Canvas halftone: sample the photo per grid cell and draw a dot whose radius
// tracks the cell's darkness. Dots are light (config.ink) on a transparent
// canvas, so the figure emerges from the dark film stage behind it.
// Pure-CSS halftone (the reference pen) gives black-on-white, which can't
// composite onto the film — canvas lets us invert + colour + keep transparency.

const CELL = 7;          // dot grid pitch in px
const OVERLAP = 1.18;    // >1 lets the darkest cells merge into near-solid ink
const GAMMA = 0.85;      // <1 lifts midtones so faces read fuller

export default function HalftonePortrait({
  config,
  height = 500,
}: {
  config: PortraitConfig;
  height?: number;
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

    const ht = config.halftone ?? {};
    const cell = ht.cell ?? CELL;
    const gamma = ht.gamma ?? GAMMA;
    const lo = ht.lo ?? 0.22; // darkness below this = bare film (no dot)
    const hi = ht.hi ?? 0.95; // darkness at/above this = max dot

    const img = new Image();
    let imgReady = false;
    let imgFailed = false;
    let w = 0;
    const h = height;

    function render() {
      w = wrap!.clientWidth;
      if (w === 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = w * dpr;
      canvas!.height = h * dpr;
      canvas!.style.width = `${w}px`;
      canvas!.style.height = `${h}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx!.clearRect(0, 0, w, h);

      const cols = Math.floor(w / cell);
      const rows = Math.floor(h / cell);
      const off = document.createElement("canvas");
      off.width = cols;
      off.height = rows;
      const octx = off.getContext("2d")!;
      octx.fillStyle = "#ffffff";
      octx.fillRect(0, 0, cols, rows);

      if (imgReady && !imgFailed) {
        setFallback(false);
        const scale = Math.min(cols / img.width, rows / img.height);
        const sw = img.width * scale;
        const sh = img.height * scale;
        octx.drawImage(img, (cols - sw) / 2, (rows - sh) / 2, sw, sh);
      } else {
        // Fallback: the name set in a bold face, so even without the photo the
        // halftone treatment is visible.
        setFallback(true);
        let fs = Math.floor(rows * 0.4);
        octx.fillStyle = "#000000";
        octx.textAlign = "center";
        octx.textBaseline = "middle";
        do {
          octx.font = `700 ${fs}px Georgia, serif`;
          fs -= 1;
        } while (fs > 6 && octx.measureText(config.fallbackText).width > cols * 0.9);
        octx.fillText(config.fallbackText, cols / 2, rows / 2);
      }

      const data = octx.getImageData(0, 0, cols, rows).data;
      const maxR = (cell / 2) * OVERLAP;
      ctx!.fillStyle = config.ink;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i = (r * cols + c) * 4;
          const lum = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255;
          const dark = 1 - lum;
          const norm = Math.min(1, Math.max(0, (dark - lo) / (hi - lo)));
          if (norm <= 0.02) continue;
          const rad = maxR * Math.pow(norm, gamma);
          if (rad < 0.35) continue;
          ctx!.beginPath();
          ctx!.arc(c * cell + cell / 2, r * cell + cell / 2, rad, 0, Math.PI * 2);
          ctx!.fill();
        }
      }
    }

    img.onload = () => { imgReady = true; render(); };
    img.onerror = () => { imgFailed = true; render(); };
    img.src = config.src;
    render();
    if (!imgReady) setFallback(true);

    const ro = new ResizeObserver(() => render());
    ro.observe(wrap);
    return () => { ro.disconnect(); img.onload = null; img.onerror = null; };
  }, [config, height]);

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
