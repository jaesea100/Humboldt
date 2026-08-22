"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./FeatureA.module.css";

const STEPS = [
  {
    numeral: "I",
    verb: "ASK",
    body: "Frame your problem in the language of your own field. Your vocabulary, your framing — no translation required on your part.",
  },
  {
    numeral: "II",
    verb: "TRAVERSE",
    body: "Humboldt maps your query to its underlying mathematical structure and searches 1,500 papers by mechanism — not keyword, not topic, not citation graph.",
  },
  {
    numeral: "III",
    verb: "DISCOVER",
    body: "Receive cross-domain hypotheses ranked by structural similarity score, each with a source citation and the precise mechanism connecting them to your problem.",
  },
];

export default function FeatureA() {
  const sectionRef = useRef<HTMLElement>(null);
  const [inView, setInView] = useState(false);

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

  return (
    <section ref={sectionRef} className={styles.section}>
      <div className={styles.inner}>

        {/* ── Left: heading ────────────────────────── */}
        <div className={`${styles.left} ${inView ? styles.visible : ""}`}>
          <p className={styles.counter}>002 / THE PROCESS</p>
          <h2 className={styles.heading}>
            Built for problems,
            <br />
            <em className={styles.headingEm}>not papers.</em>
          </h2>
          <p className={styles.body}>
            A guided flow through three phases — from problem framing to
            cross-domain hypothesis — grounded in structural similarity,
            not keyword overlap.
          </p>
          <a href="/access" className={styles.cta}>Request early access →</a>
        </div>

        {/* ── Right: steps ──────────────────────────── */}
        <div className={styles.steps}>
          {STEPS.map((s, i) => (
            <div
              key={s.numeral}
              className={`${styles.step} ${inView ? styles.visible : ""}`}
              style={{ transitionDelay: inView ? `${100 + i * 150}ms` : "0ms" }}
            >
              <div className={styles.stepHead}>
                <span className={styles.stepVerb}>{s.verb}</span>
                <span className={styles.stepNumeral}>{s.numeral}</span>
              </div>
              <p className={styles.stepBody}>{s.body}</p>
            </div>
          ))}
        </div>

      </div>
    </section>
  );
}
