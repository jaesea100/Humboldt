"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";
import styles from "./FinalCTA.module.css";

const FLOAT_IMAGES = [
  {
    src: "https://images.unsplash.com/photo-1462275646964-a0e3386b89fa?w=300&q=80",
    alt: "",
    cls: "fi1",
    w: 200,
    h: 260,
  },
  {
    src: "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=300&q=80",
    alt: "",
    cls: "fi2",
    w: 180,
    h: 230,
  },
  {
    src: "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=300&q=80",
    alt: "",
    cls: "fi3",
    w: 220,
    h: 285,
  },
  {
    src: "https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=300&q=80",
    alt: "",
    cls: "fi4",
    w: 195,
    h: 260,
  },
  {
    src: "https://images.unsplash.com/photo-1490750967868-88df5691cc8e?w=300&q=80",
    alt: "",
    cls: "fi5",
    w: 190,
    h: 240,
  },
  {
    src: "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=300&q=80",
    alt: "",
    cls: "fi6",
    w: 215,
    h: 270,
  },
];

export default function FinalCTA() {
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
      {/* Floating botanical images — desktop only */}
      {FLOAT_IMAGES.map((img) => (
        <div
          key={img.cls}
          className={`${styles.floatImg} ${styles[img.cls as keyof typeof styles]} ${inView ? styles.floatVisible : ""}`}
          aria-hidden="true"
        >
          <Image
            src={img.src}
            alt={img.alt}
            width={img.w}
            height={img.h}
            style={{ objectFit: "cover", width: "100%", height: "100%" }}
          />
        </div>
      ))}

      {/* Central CTA content */}
      <div className={`${styles.content} ${inView ? styles.visible : ""}`}>
        <h2 className={styles.heading}>
          All of knowledge
          <br />
          is one system.
        </h2>

        <p className={styles.subtext}>
          Alexander von Humboldt spent his life proving it.
          <br />
          Now you can search it.
        </p>

        <a href="/access" className={styles.cta}>
          REQUEST EARLY ACCESS
        </a>

        <p className={styles.meta}>
          1,500 PAPERS · 3 FIELDS · LAUNCHING 2026
        </p>
      </div>
    </section>
  );
}
