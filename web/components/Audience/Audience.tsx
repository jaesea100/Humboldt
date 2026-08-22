"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./Audience.module.css";

const CARDS = [
  {
    tag: "RESEARCHERS",
    title: "Finding the mechanism behind your hypothesis in a field you've never read.",
    body: "Surface structural analogues from outside your discipline.",
  },
  {
    tag: "GRADUATE STUDENTS",
    title: "Discovering that your question has already been answered — in a different language.",
    body: "Find prior work that doesn't share your keywords.",
  },
  {
    tag: "RESEARCH TEAMS",
    title: "Mapping the full landscape of a problem before committing to an approach.",
    body: "See what adjacent fields already know about your challenge.",
  },
];

export default function Audience() {
  const sectionRef = useRef<HTMLElement>(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) { setInView(true); observer.disconnect(); }
      },
      { threshold: 0.1 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return (
    <section ref={sectionRef} className={styles.section}>
      <div className={styles.inner}>
        <div className={`${styles.header} ${inView ? styles.visible : ""}`}>
          <p className={styles.counter}>003 / WHO IT'S FOR</p>
          <h2 className={styles.heading}>
            Built for researchers who think across boundaries.
          </h2>
        </div>

        <div className={styles.cards}>
          {CARDS.map((card, i) => (
            <article
              key={i}
              className={`${styles.card} ${inView ? styles.visible : ""}`}
              style={{ transitionDelay: inView ? `${i * 120}ms` : "0ms" }}
            >
              <p className={styles.cardTag}>{card.tag}</p>
              <h3 className={styles.cardTitle}>{card.title}</h3>
              <p className={styles.cardBody}>{card.body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
