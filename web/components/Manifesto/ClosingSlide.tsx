"use client";

import pageStyles from "@/app/manifesto/page.module.css";
import styles from "./Manifesto.module.css";
import type { SlideVisual } from "./ManifestoEntry";

export default function ClosingSlide({
  visual = "shown",
  stacked = false,
}: {
  visual?: SlideVisual;
  /** Accessible fallback layout: normal document flow, no slide animation. */
  stacked?: boolean;
}) {
  const visualClass =
    visual === "shown" ? styles.slideShown : visual === "above" ? styles.slideAbove : styles.slideBelow;

  return (
    <section
      className={`${styles.entry} ${pageStyles.closingStage} ${stacked ? styles.entryStacked : visualClass}`}
    >
      <div className={pageStyles.closing}>
        <p className={pageStyles.closingLine}>
          A bicycle shop. A burr on a sleeve. A rock layer nobody expected. Each one a trespasser's discovery.
        </p>
        <p className={pageStyles.closingEmphasis}>
          Humboldt makes the crossing a query, not an accident.
        </p>
        <a href="/access" className={pageStyles.closingCta}>
          REQUEST ACCESS
        </a>
      </div>
    </section>
  );
}
