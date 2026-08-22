"use client";

import { useEffect, useRef, useState } from "react";
import { useTypewriter } from "@/hooks/useTypewriter";
import styles from "./HowItWorks.module.css";

const BENEFITS = [
  {
    num: "01",
    title: "Finds equivalences, not keywords",
    body: "Your query is mapped to the mathematical structure of a problem — not its vocabulary. The same dynamics appear under different names across every discipline.",
  },
  {
    num: "02",
    title: "1,500 papers. Four disciplines.",
    body: "Biology, economics, physics, computer science — indexed at the level of mechanism, not topic. The paper you would never have thought to search for is already in the corpus.",
  },
  {
    num: "03",
    title: "Returns hypotheses you can test",
    body: "Every cross-domain connection comes with a citation, a structural similarity score, and the underlying mechanism — a concrete starting point for real research.",
  },
];

export default function HowItWorks() {
  const sectionRef = useRef<HTMLElement>(null);
  const [inView,        setInView]        = useState(false);
  const [line2Enabled,  setLine2Enabled]  = useState(false);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) { setInView(true); observer.disconnect(); }
      },
      { threshold: 0.06 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const { displayed: line1, cursorOn: cur1 } = useTypewriter(
    "Less time translating.",
    36,
    inView,
    () => setLine2Enabled(true)
  );

  const { displayed: line2, cursorOn: cur2 } = useTypewriter(
    "More time discovering.",
    36,
    line2Enabled
  );

  return (
    <section ref={sectionRef} className={styles.section}>
      <div className={styles.inner}>

        {/* ── Counter + heading ───────────────────── */}
        <div className={`${styles.top} ${inView ? styles.visible : ""}`}>
          <p className={styles.counter}>001 / WHAT IT DOES</p>
          <h2 className={styles.heading}>
            <span className={styles.headingMuted}>
              {line1}{cur1 && <span className="tw-cursor">|</span>}
            </span>
            {line2Enabled && (
              <>
                <br />
                {line2}{cur2 && <span className="tw-cursor">|</span>}
              </>
            )}
          </h2>
        </div>

        {/* ── Rule ────────────────────────────────── */}
        <div className={`${styles.rule} ${inView ? styles.ruleVisible : ""}`} />

        {/* ── Benefits grid ───────────────────────── */}
        <div className={styles.benefits}>
          {BENEFITS.map((b, i) => (
            <div
              key={b.num}
              className={`${styles.benefit} ${inView ? styles.visible : ""}`}
              style={{ transitionDelay: inView ? `${220 + i * 130}ms` : "0ms" }}
            >
              <span className={styles.num}>{b.num}</span>
              <p className={styles.benefitTitle}>{b.title}</p>
              <p className={styles.benefitBody}>{b.body}</p>
            </div>
          ))}
        </div>

      </div>
    </section>
  );
}
