"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./FAQ.module.css";

const QUESTIONS = [
  {
    q: "How do we get access?",
    a: "Request early access. We onboard research teams on a rolling basis and work through a real research challenge with you during the first session.",
  },
  {
    q: "What is Humboldt?",
    a: "Humboldt is a cross-domain research discovery platform. It indexes 1,500+ papers across biology, economics, physics, and computer science — not by topic or keyword, but by structural mechanism — and surfaces connections between fields that no domain-specific search would find.",
  },
  {
    q: "Do we need expertise in other disciplines?",
    a: "No. You describe your problem in the language of your own field. Humboldt handles the translation. Every result comes with enough context to evaluate relevance without needing background in the source discipline.",
  },
  {
    q: "How is Humboldt different from Google Scholar or semantic search?",
    a: "Keyword and semantic search find papers that use similar language. Humboldt finds papers that describe the same mathematical structure — regardless of vocabulary, field, or era. A 1960s thermodynamics result can match a 2010s network economics paper because the underlying dynamics are equivalent.",
  },
  {
    q: "Who uses Humboldt?",
    a: "Research teams, doctoral students, and independent researchers who routinely encounter problems that feel solved — just not in their field. If you suspect that the hard part of your problem has already been worked out somewhere, Humboldt is designed to find it.",
  },
  {
    q: "How does Humboldt find structural equivalences?",
    a: "Each paper is embedded into a vector space that represents its underlying mechanisms — not its surface content. Queries are mapped into the same space. Results are ranked by vector similarity, which captures how closely two descriptions share a causal or mathematical structure, regardless of the words used.",
  },
];

export default function FAQ() {
  const sectionRef = useRef<HTMLElement>(null);
  const [inView, setInView] = useState(false);
  const [open, setOpen] = useState<number | null>(null);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([e]) => { if (e.isIntersecting) { setInView(true); obs.disconnect(); } },
      { threshold: 0.06 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  function toggle(i: number) {
    setOpen(prev => prev === i ? null : i);
  }

  return (
    <section ref={sectionRef} className={styles.section}>
      <div className={styles.inner}>

        <div className={`${styles.titleBlock} ${inView ? styles.visible : ""}`}>
          <h2 className={styles.heading}>Frequently asked questions</h2>
        </div>

        <div className={styles.list}>
          {QUESTIONS.map((item, i) => (
            <div
              key={i}
              className={`${styles.item} ${inView ? styles.visible : ""}`}
              style={{ transitionDelay: inView ? `${80 + i * 60}ms` : "0ms" }}
            >
              <button
                className={styles.question}
                onClick={() => toggle(i)}
                aria-expanded={open === i}
              >
                <span className={styles.questionText}>{item.q}</span>
                <span className={styles.icon} aria-hidden="true">
                  {open === i ? "−" : "+"}
                </span>
              </button>
              <div
                className={styles.answer}
                style={{ maxHeight: open === i ? "400px" : "0px" }}
              >
                <p className={styles.answerText}>{item.a}</p>
              </div>
              <div className={styles.rule} />
            </div>
          ))}
        </div>

      </div>
    </section>
  );
}
