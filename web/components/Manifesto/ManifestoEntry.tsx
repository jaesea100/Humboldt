"use client";

import { useEffect, useState } from "react";
import { useTypewriter } from "@/hooks/useTypewriter";
import GlyphPortrait from "./GlyphPortrait";
import styles from "./Manifesto.module.css";
import type { ManifestoEntry as Entry } from "./manifestoData";

export type SlideVisual = "shown" | "above" | "below";

export default function ManifestoEntry({
  entry,
  visual,
  stacked = false,
}: {
  entry: Entry;
  visual: SlideVisual;
  /** Accessible fallback layout: normal document flow, no slide animation. */
  stacked?: boolean;
}) {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  const active = stacked || visual === "shown";
  const { displayed, cursorOn } = useTypewriter(entry.quote, 26, active && !reduced);
  const quoteText = reduced ? entry.quote : displayed;

  const visualClass =
    visual === "shown" ? styles.slideShown : visual === "above" ? styles.slideAbove : styles.slideBelow;

  return (
    <section
      id={`entry-${entry.id}`}
      className={`${styles.entry} ${styles.entryPadding} ${
        entry.tone === "sepia" ? styles.eraSepia : styles.eraSilver
      } ${stacked ? styles.entryStacked : visualClass}`}
    >
      <div
        className={styles.portraitFull}
        style={(() => {
          const pct = entry.portrait.widthPct ?? 1;
          const { leftVw } = entry.portrait;
          const widthOverride =
            pct !== 1 || leftVw !== undefined
              ? leftVw !== undefined
                ? { width: `${pct * 100}vw`, left: 0, marginLeft: `${leftVw}vw` }
                : { width: `${pct * 100}vw`, marginLeft: `${-pct * 50}vw` }
              : null;
          if (entry.portrait.fullScreen) return { height: "100svh", ...widthOverride };
          if (entry.portrait.aspect)
            return { aspectRatio: String(entry.portrait.aspect), ...widthOverride };
          return widthOverride ?? undefined;
        })()}
      >
        <GlyphPortrait
          config={entry.portrait}
          height={entry.portrait.aspect || entry.portrait.fullScreen ? "100%" : "75svh"}
          animate={active}
          motion={false}
          cell={4}
        />
      </div>

      <div className={styles.textOverlay}>
        <h2 className={styles.name}>{entry.name}</h2>

        <figure className={styles.quoteBlock}>
          <blockquote className={styles.quote}>
            {entry.quoteAttribution ? <>&ldquo;{quoteText}&rdquo;</> : quoteText}
            {cursorOn && !reduced && <span className="tw-cursor">▌</span>}
          </blockquote>
          {entry.quoteAttribution && (
            <figcaption className={styles.attribution}>— {entry.quoteAttribution}</figcaption>
          )}
        </figure>

        <p className={styles.body}>{entry.body}</p>
      </div>
    </section>
  );
}
