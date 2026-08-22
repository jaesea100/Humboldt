"use client";

import { useEffect, useRef } from "react";
import styles from "./GlyphMap.module.css";

// The Manifesto's background is a quiet film field rather than a star map.
// Keep the map's marks similarly typographic and archival: letters, figures,
// and printing punctuation instead of mathematical sparkle symbols.
const GLYPHS = "aeinorstcluv0123456789.,:;";

function randomGlyph() {
  return GLYPHS[Math.floor(Math.random() * GLYPHS.length)];
}

export default function GlyphMap() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const image = new Image();
    image.src = "/access/world-map-reference.png";
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let cells: Array<{ x: number; y: number; alpha: number; seed: number; glyph: string }> = [];
    let frame = 0;
    let lastFrame = 0;

    function buildMap() {
      cancelAnimationFrame(frame);
      const width = canvas!.clientWidth;
      const height = canvas!.clientHeight;
      if (!width || !height) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = width * dpr;
      canvas!.height = height * dpr;
      context!.setTransform(dpr, 0, 0, dpr, 0, 0);
      // Let the world extend beyond the frame. The small horizontal stretch
      // opens the Atlantic and Pacific gaps without reducing the map to a
      // centered illustration.
      const mapWidth = width * (width < 768 ? 2.1 : 1.16);
      const mapHeight = height * 1.02;
      const mapTop = (height - mapHeight) / 2;
      const mapLeft = (width - mapWidth) / 2;
      const sample = document.createElement("canvas");
      sample.width = width;
      sample.height = height;
      const sampleContext = sample.getContext("2d")!;
      sampleContext.drawImage(image, mapLeft, mapTop, mapWidth, mapHeight);
      const pixels = sampleContext.getImageData(0, 0, width, height).data;

      // A larger pitch gives each mark its own air, like the hero's text grid.
      const cell = Math.max(8, Math.round(width / 170));
      cells = [];

      for (let y = cell / 2; y < height; y += cell) {
        for (let x = cell / 2; x < width; x += cell) {
          const index = (Math.floor(y) * width + Math.floor(x)) * 4;
          const brightness = (pixels[index] + pixels[index + 1] + pixels[index + 2]) / 3;
          if (brightness < 238) continue;
          cells.push({
            x,
            y,
            alpha: 0.34 + ((x + y) % 4) * 0.11,
            seed: Math.floor(x * 13 + y * 7),
            glyph: randomGlyph(),
          });
        }
      }

      drawFrame(performance.now());
    }

    function drawFrame(time: number) {
      if (!cells.length) return;
      if (!reducedMotion && time - lastFrame < 1000 / 30) {
        frame = requestAnimationFrame(drawFrame);
        return;
      }
      lastFrame = time;
      const width = canvas!.clientWidth;
      const height = canvas!.clientHeight;
      const cell = Math.max(8, Math.round(width / 170));
      context!.clearRect(0, 0, width, height);
      context!.font = `400 ${Math.round(cell * 0.68)}px var(--font-mono), monospace`;
      context!.textAlign = "center";
      context!.textBaseline = "middle";
      const flow = time * 0.0011;

      for (const glyphCell of cells) {
        // A shared, low-frequency current makes the continent breathe as one
        // field. It is intentionally coherent (not per-cell jitter), so the
        // letters move without breaking the map into visual noise.
        const driftX = reducedMotion
          ? 0
          : Math.sin(flow + glyphCell.x * 0.012 + glyphCell.y * 0.004) * 1.1;
        const driftY = reducedMotion
          ? 0
          : Math.cos(flow * 0.86 + glyphCell.x * 0.007 - glyphCell.y * 0.012) * 0.85;
        context!.fillStyle = `rgba(255,255,255,${glyphCell.alpha})`;
        context!.fillText(glyphCell.glyph, glyphCell.x + driftX, glyphCell.y + driftY);
      }

      if (!reducedMotion) frame = requestAnimationFrame(drawFrame);
    }

    image.onload = buildMap;
    const observer = new ResizeObserver(buildMap);
    observer.observe(canvas);
    const shuffleTimer = window.setInterval(() => {
      if (reducedMotion || !cells.length) return;
      // Same separation of concerns as the home hero: the grid is locked in
      // place and only a small handful of characters are replaced over time.
      const changes = Math.min(64, Math.max(18, Math.floor(cells.length * 0.006)));
      for (let index = 0; index < changes; index++) {
        cells[Math.floor(Math.random() * cells.length)].glyph = randomGlyph();
      }
    }, 80);
    return () => {
      cancelAnimationFrame(frame);
      clearInterval(shuffleTimer);
      observer.disconnect();
    };
  }, []);

  return <canvas ref={canvasRef} className={styles.canvas} aria-hidden="true" />;
}
