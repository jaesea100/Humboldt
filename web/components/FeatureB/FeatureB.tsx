"use client";

import { useEffect, useRef, useState } from "react";
import { useTypewriter } from "@/hooks/useTypewriter";
import styles from "./FeatureB.module.css";

export default function FeatureB() {
  const sectionRef = useRef<HTMLElement>(null);
  const [inView,         setInView]         = useState(false);
  const [rightEnabled,   setRightEnabled]   = useState(false);
  const [amberL1Enabled, setAmberL1Enabled] = useState(false);
  const [amberL2Enabled, setAmberL2Enabled] = useState(false);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([e]) => { if (e.isIntersecting) { setInView(true); obs.disconnect(); } },
      { threshold: 0.07 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const { displayed: leftTitle, cursorOn: leftC } = useTypewriter(
    "Trophic cascade propagation in food webs",
    30,
    inView,
    () => setRightEnabled(true)
  );

  const { displayed: rightTitle, cursorOn: rightC } = useTypewriter(
    "Financial contagion through banking networks",
    30,
    rightEnabled,
    () => setAmberL1Enabled(true)
  );

  const { displayed: amberL1, cursorOn: amberC1 } = useTypewriter(
    "0 SHARED AUTHORS · 0 SHARED CITATIONS · 0 OVERLAPPING KEYWORDS",
    22,
    amberL1Enabled,
    () => setAmberL2Enabled(true)
  );

  const { displayed: amberL2, cursorOn: amberC2 } = useTypewriter(
    "CONNECTED BY STRUCTURE ALONE",
    22,
    amberL2Enabled
  );

  return (
    <section ref={sectionRef} className={styles.section}>
      <div className={styles.inner}>

        {/* ── Header ──────────────────────────────── */}
        <div className={`${styles.header} ${inView ? styles.visible : ""}`}>
          <p className={styles.counter}>003 / THE PROOF</p>
          <h2 className={styles.heading}>
            The connection exists
            <br />
            <em className={styles.headingEm}>only in the structure.</em>
          </h2>
        </div>

        {/* ── Proof row ───────────────────────────── */}
        <div
          className={`${styles.proof} ${inView ? styles.visible : ""}`}
          style={{ transitionDelay: inView ? "180ms" : "0ms" }}
        >
          <div className={styles.card}>
            <span className={styles.cardField}>BIOLOGY</span>
            <p className={styles.cardTitle}>
              {leftTitle}{leftC && <span className="tw-cursor">|</span>}
            </p>
            <span className={styles.cardCite}>May, R.M. (1973)</span>
          </div>

          <div className={styles.connector}>
            <div className={styles.connLine} />
            <div className={styles.connCenter}>
              <span className={styles.connEq}>≡</span>
              <span className={styles.connScore}>0.91</span>
            </div>
            <div className={styles.connLine} />
          </div>

          <div className={styles.card}>
            <span className={styles.cardField}>ECONOMICS</span>
            <p className={styles.cardTitle}>
              {rightTitle}{rightC && <span className="tw-cursor">|</span>}
            </p>
            <span className={styles.cardCite}>Allen &amp; Gale (2000)</span>
          </div>
        </div>

        {/* ── Amber labels ────────────────────────── */}
        {amberL1Enabled && (
          <div className={styles.meta}>
            <p className={styles.metaLine1}>
              {amberL1}{amberC1 && <span className="tw-cursor">|</span>}
            </p>
            {amberL2Enabled && (
              <p className={styles.metaLine2}>
                {amberL2}{amberC2 && <span className="tw-cursor">|</span>}
              </p>
            )}
          </div>
        )}

      </div>
    </section>
  );
}
