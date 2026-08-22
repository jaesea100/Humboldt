"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";
import styles from "./Discovery.module.css";

function countUp(
  target: number,
  duration: number,
  setter: (v: number) => void
) {
  const start = performance.now();
  function tick(now: number) {
    const progress = Math.min((now - start) / duration, 1);
    setter(Math.round(progress * target));
    if (progress < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

export default function Discovery() {
  const sectionRef = useRef<HTMLElement>(null);
  const [visible, setVisible] = useState(false);
  const [fields, setFields] = useState(0);
  const [hypotheses, setHypotheses] = useState(0);
  const [zeroPhase, setZeroPhase] = useState<"hidden" | "in" | "pulse">("hidden");

  useEffect(() => {
    const section = sectionRef.current;
    if (!section) return;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        observer.disconnect();

        setVisible(true);
        countUp(3, 400, setFields);
        countUp(847, 800, setHypotheses);

        // "0" — fade in, then single scale pulse
        setTimeout(() => {
          setZeroPhase("in");
          setTimeout(() => setZeroPhase("pulse"), 650);
          setTimeout(() => setZeroPhase("in"), 1200);
        }, 200);
      },
      { threshold: 0.15 }
    );

    observer.observe(section);
    return () => observer.disconnect();
  }, []);

  return (
    <section ref={sectionRef} className={styles.section}>
      {/* Left column */}
      <div className={`${styles.left} ${visible ? styles.leftVisible : ""}`}>
        <p className={styles.counter}>001 / THE DISCOVERY</p>

        <h2 className={styles.heading}>
          The connection exists only in the structure&nbsp;of the ideas.
        </h2>

        <p className={styles.body}>
          A query about cascading network failure. The top result was an ecology
          paper. No shared authors. No shared citations. No overlapping keywords.
        </p>

        <div className={styles.stats}>
          <div className={styles.statRow}>
            <span className={styles.statNum}>{fields}</span>
            <span className={styles.statLabel}>FIELDS INDEXED</span>
          </div>

          <div className={styles.statRow}>
            <span className={styles.statNum}>{hypotheses}</span>
            <span className={styles.statLabel}>CROSS-DOMAIN HYPOTHESES</span>
          </div>

          <div className={styles.statRow}>
            <span
              className={`${styles.statNumAmber} ${
                zeroPhase !== "hidden" ? styles.zeroIn : ""
              } ${zeroPhase === "pulse" ? styles.zeroPulse : ""}`}
            >
              0
            </span>
            <span className={styles.statLabel}>
              SHARED CITATIONS BETWEEN TOP CROSS-DOMAIN MATCHES
            </span>
          </div>
        </div>
      </div>

      {/* Right column — full-height botanical image, flush to section edge */}
      <div className={styles.right}>
        <Image
          src="https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=900&q=80"
          alt=""
          fill
          style={{ objectFit: "cover", objectPosition: "center" }}
          priority
          aria-hidden="true"
        />
        {/* Gradient bleeds the image into the left text column */}
        <div className={styles.imageGradient} aria-hidden="true" />
      </div>
    </section>
  );
}
