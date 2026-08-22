"use client";

import { useEffect, useRef } from "react";
import styles from "./ScatterSection.module.css";

const ELEMENTS = [
  { label: "ECOLOGY",        sx: -36, sy: -22, rot: -8,  size: "lg" as const },
  { label: "ECONOMICS",      sx:  34, sy: -26, rot:  6,  size: "md" as const },
  { label: "FLUID DYNAMICS", sx: -42, sy:  10, rot: -12, size: "md" as const },
  { label: "NEUROSCIENCE",   sx:  40, sy:  14, rot:  9,  size: "lg" as const },
  { label: "THERMODYNAMICS", sx: -22, sy:  30, rot: -5,  size: "sm" as const },
  { label: "EVOL. BIOLOGY",  sx:  24, sy: -36, rot:  11, size: "sm" as const },
  { label: "NETWORK THEORY", sx:   4, sy:  34, rot:  -3, size: "md" as const },
];

const SIZE_CLASS = { lg: styles.sizeLg, md: styles.sizeMd, sm: styles.sizeSm };

export default function ScatterSection() {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const elRefs    = useRef<(HTMLDivElement | null)[]>(Array(ELEMENTS.length).fill(null));
  const centerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const wrapper = wrapperRef.current;
    if (!wrapper) return;

    // Geometry — cached to keep scroll handler reflow-free
    let wrapperTop = 0;
    let scrollable = 0;
    let vw = window.innerWidth;
    let vh = window.innerHeight;

    // Half-dimensions measured once so the hot path avoids calc()
    const offsets: { hw: number; hh: number }[] = [];

    function cacheGeometry() {
      vw = window.innerWidth;
      vh = window.innerHeight;
      wrapperTop = wrapper!.getBoundingClientRect().top + window.scrollY;
      scrollable = wrapper!.offsetHeight - vh;
      elRefs.current.forEach((el, i) => {
        offsets[i] = el
          ? { hw: el.offsetWidth / 2, hh: el.offsetHeight / 2 }
          : { hw: 0, hh: 0 };
      });
    }

    let raf: number;
    let lastTime  = 0;
    let targetP   = 0;
    // Two-stage lerp: smoothedP (velocity) → currentP (position)
    // Stage-1 is faster and tracks the scroll target.
    // Stage-2 is slower and tracks stage-1, creating ease-in / ease-out.
    let smoothedP = 0;
    let currentP  = 0;

    function updateTarget() {
      if (scrollable <= 0) return;
      targetP = Math.max(0, Math.min(1, (window.scrollY - wrapperTop) / scrollable));
    }

    function tick(now: number) {
      const dt  = lastTime ? Math.min(now - lastTime, 50) : 16.67;
      lastTime  = now;

      // Frame-rate-independent factors
      // Base 0.78 → ~0.22 per frame at 60 fps (stage 1, responsive)
      // Base 0.88 → ~0.12 per frame at 60 fps (stage 2, silky)
      const f1 = 1 - Math.pow(0.78, dt / 16.67);
      const f2 = 1 - Math.pow(0.88, dt / 16.67);

      smoothedP += (targetP  - smoothedP) * f1;
      currentP  += (smoothedP - currentP) * f2;

      const p = currentP;

      ELEMENTS.forEach((el, i) => {
        const dom = elRefs.current[i];
        if (!dom) return;
        const { hw, hh } = offsets[i] ?? { hw: 0, hh: 0 };
        // Pure-pixel translate3d — no calc(), no %, GPU compositor layer
        const x   = (el.sx / 100) * vw * p;
        const y   = (el.sy / 100) * vh * p;
        const rot = el.rot * p;
        dom.style.transform =
          `translate3d(${-hw + x}px, ${-hh + y}px, 0) rotate(${rot}deg)`;
      });

      if (centerRef.current) {
        centerRef.current.style.opacity = String(Math.min(1, p * 2));
      }

      raf = requestAnimationFrame(tick);
    }

    cacheGeometry();
    window.addEventListener("scroll", updateTarget, { passive: true });
    window.addEventListener("resize", cacheGeometry, { passive: true });
    updateTarget();
    raf = requestAnimationFrame(tick);

    return () => {
      window.removeEventListener("scroll", updateTarget);
      window.removeEventListener("resize", cacheGeometry);
      cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div ref={wrapperRef} className={styles.wrapper}>
      <div className={styles.sticky}>
        <div className={styles.inner}>

          <div ref={centerRef} className={styles.center} style={{ opacity: 0 }}>
            <h2 className={styles.heading}>
              All of knowledge
              <br />
              <span className={styles.muted}>is one system.</span>
            </h2>
            <p className={styles.sub}>
              Alexander von Humboldt spent his life proving it.
              <br />
              Now you can search it.
            </p>
            <a href="/access" className={styles.cta}>
              REQUEST EARLY ACCESS
            </a>
            <p className={styles.meta}>1,500 PAPERS · EVERY DOMAIN · LAUNCHING 2026</p>
          </div>

          {ELEMENTS.map((el, i) => (
            <div
              key={el.label}
              ref={(node) => { elRefs.current[i] = node; }}
              className={`${styles.el} ${SIZE_CLASS[el.size]}`}
              style={{ zIndex: ELEMENTS.length - i }}
            >
              {el.label}
            </div>
          ))}

        </div>
      </div>
    </div>
  );
}
