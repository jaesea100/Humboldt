"use client";

import { useEffect, useRef } from "react";
import styles from "./WorldsFairFooter.module.css";

const lineSet = Array.from(
  " hierarchical load redistribution — trophic cascade propagation — mechanism abstraction — threshold effect — feedback loop — structural equivalence — vector similarity — causal structure — cross-domain hypothesis — cascading network failure — adaptation under constraint — canonical sentence "
);
const randomSet = Array.from(" .,:;*+![]{}<>-~");

const CHAR_W = 4;
const CHAR_H = 6;
const FPS = 30;
const INTERVAL = 1000 / FPS;

// Tier constants matching brightness thresholds
const TIER_GHOST  = 0; // brightness < 50  — ghost randomSet  0.08
const TIER_DENSE  = 1; // brightness < 90  — dense lineSet    0.85
const TIER_MID    = 2; // brightness < 140 — mid lineSet      0.50
const TIER_SPARSE = 3; // brightness < 190 — sparse randomSet 0.18
const TIER_EMPTY  = 4; // brightness >= 190 — nothing

export default function WorldsFairFooter() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let shuffleTimer = 0;

    const img = new Image();
    img.src = "/world_fair.jpg";
    img.onload = () => {
      canvas.width = canvas.offsetWidth;
      const aspectRatio = img.naturalHeight / img.naturalWidth;
      canvas.height = Math.floor(canvas.width * aspectRatio * 0.70);

      const off = document.createElement("canvas");
      off.width = img.naturalWidth;
      off.height = img.naturalHeight;
      const offCtx = off.getContext("2d")!;
      offCtx.drawImage(img, 0, 0);
      const pixels = offCtx.getImageData(0, 0, off.width, off.height).data;

      const cols = Math.floor(canvas.width / CHAR_W);
      const rows = Math.floor(canvas.height / CHAR_H);

      const cropX = Math.floor(img.naturalWidth * 0.15);
      const cropW = Math.floor(img.naturalWidth * 0.70);

      // Build tier map and initial char grid from image brightness — computed once
      const tierMap: number[][] = [];
      const charGrid: string[][] = [];

      for (let row = 0; row < rows; row++) {
        tierMap[row] = [];
        charGrid[row] = [];
        for (let col = 0; col < cols; col++) {
          const px = cropX + Math.floor((col / cols) * cropW);
          const py = Math.floor((row / rows) * img.naturalHeight);
          const i = (py * img.naturalWidth + px) * 4;
          const brightness = (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3;

          let tier: number;
          if      (brightness < 50)  tier = TIER_GHOST;
          else if (brightness < 90)  tier = TIER_DENSE;
          else if (brightness < 140) tier = TIER_MID;
          else if (brightness < 190) tier = TIER_SPARSE;
          else                       tier = TIER_EMPTY;

          tierMap[row][col] = tier;
          charGrid[row][col] =
            tier === TIER_DENSE || tier === TIER_MID
              ? lineSet[Math.floor(Math.random() * lineSet.length)]
              : tier === TIER_GHOST || tier === TIER_SPARSE
              ? randomSet[Math.floor(Math.random() * randomSet.length)]
              : "";
        }
      }

      // Shuffle — same pattern as hero: 60 random cells every 12ms
      shuffleTimer = window.setInterval(() => {
        for (let i = 0; i < 800; i++) {
          const r = Math.floor(Math.random() * rows);
          const c = Math.floor(Math.random() * cols);
          const tier = tierMap[r]?.[c];
          if (tier === TIER_DENSE || tier === TIER_MID) {
            charGrid[r][c] = lineSet[Math.floor(Math.random() * lineSet.length)];
          } else if (tier === TIER_GHOST || tier === TIER_SPARSE) {
            charGrid[r][c] = randomSet[Math.floor(Math.random() * randomSet.length)];
          }
        }
      }, 40);

      // Draw loop — 30fps cap, same as hero
      let lastTime = 0;

      function drawFrame(ts: number) {
        rafId = requestAnimationFrame(drawFrame);
        const elapsed = ts - lastTime;
        if (elapsed < INTERVAL) return;
        lastTime = ts - (elapsed % INTERVAL);

        ctx!.clearRect(0, 0, canvas!.width, canvas!.height);
        ctx!.font = `${CHAR_H}px monospace`;
        ctx!.textBaseline = "alphabetic";

        for (let row = 0; row < rows; row++) {
          for (let col = 0; col < cols; col++) {
            const tier = tierMap[row][col];
            const char = charGrid[row][col];
            if (!char || tier === TIER_EMPTY) continue;

            if      (tier === TIER_GHOST)  ctx!.fillStyle = "rgba(247,243,238,0.08)";
            else if (tier === TIER_DENSE)  ctx!.fillStyle = "rgba(247,243,238,0.85)";
            else if (tier === TIER_MID)    ctx!.fillStyle = "rgba(247,243,238,0.50)";
            else if (tier === TIER_SPARSE) ctx!.fillStyle = "rgba(247,243,238,0.18)";

            ctx!.fillText(char, col * CHAR_W, row * CHAR_H + CHAR_H);
          }
        }
      }

      rafId = requestAnimationFrame(drawFrame);
    };

    // Fade in once when canvas enters viewport
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting) {
          canvas.style.opacity = "1";
          observer.unobserve(canvas);
        }
      },
      { threshold: 0.05 }
    );
    observer.observe(canvas);

    return () => {
      cancelAnimationFrame(rafId);
      clearInterval(shuffleTimer);
      observer.disconnect();
    };
  }, []);

  return (
    <footer className={styles.footer}>
      <div className={styles.navStrip}>
        <span className={styles.copyright}>© 2026 HUMBOLDT</span>
        <nav className={styles.links}>
          <a href="/manifesto" className={styles.link}>MANIFESTO</a>
          <span className={styles.divider}>·</span>
          <a href="#" className={styles.link}>PRIVACY</a>
          <span className={styles.divider}>·</span>
          <a href="#" className={styles.link}>TERMS</a>
        </nav>
      </div>

      <canvas
        ref={canvasRef}
        className={styles.canvas}
        aria-label="1893 World's Fair, Court of Honor, Chicago"
      />

      <p className={styles.caption}>
        1893 · COURT OF HONOR · CHICAGO WORLD&#39;S FAIR
      </p>
    </footer>
  );
}
