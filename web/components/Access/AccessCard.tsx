"use client";

import GlyphWordmark from "./GlyphWordmark";
import TiltCard from "./TiltCard";
import styles from "./AccessCard.module.css";

export default function AccessCard() {
  return (
    <TiltCard className={styles.tiltWrap}>
      <div className={styles.card}>
        <div className={styles.wordmarkStage}>
          <GlyphWordmark text="HUMBOLDT" ink="#2A2018" />
        </div>
      </div>
    </TiltCard>
  );
}
