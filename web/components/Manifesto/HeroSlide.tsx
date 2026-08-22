"use client";

import { BlurIn } from "./BlurIn";
import pageStyles from "@/app/manifesto/page.module.css";
import styles from "./Manifesto.module.css";
import type { SlideVisual } from "./ManifestoEntry";

export default function HeroSlide({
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
    <section className={`${styles.entry} ${pageStyles.firstScreen} ${stacked ? styles.entryStacked : visualClass}`}>
      <BlurIn word={<>The best ideas<br />are trespassers.</>} duration={2.8} />
    </section>
  );
}
