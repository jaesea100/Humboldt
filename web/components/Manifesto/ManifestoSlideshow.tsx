"use client";

import { useEffect, useRef, useState } from "react";
import ClosingSlide from "./ClosingSlide";
import HeroSlide from "./HeroSlide";
import ManifestoEntry, { type SlideVisual } from "./ManifestoEntry";
import styles from "./ManifestoSlideshow.module.css";
import type { ManifestoEntry as Entry } from "./manifestoData";

// Must match the CSS transition duration on .entry in Manifesto.module.css.
const TRANSITION_MS = 520;

// Oevra-style paginated slideshow: the whole page (hero → each innovator →
// closing) is one pinned sequence. Every wheel/swipe/arrow-key step plays a
// full exit animation for the current slide, THEN (only once that's
// finished) an enter animation for the next — a slide is fully cleared
// before the next one appears, not a continuous crossfade. There's nothing
// to scroll past at either end, so the page simply ignores input beyond the
// first or last slide rather than releasing to normal scroll.
export default function ManifestoSlideshow({ entries }: { entries: Entry[] }) {
  const total = entries.length + 2; // hero + innovators + closing
  const [reduced, setReduced] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const [pendingIndex, setPendingIndex] = useState<number | null>(null);
  const [phase, setPhase] = useState<"idle" | "exiting" | "entering">("idle");

  const activeRef = useRef(activeIndex);
  const busyRef = useRef(false);

  useEffect(() => {
    activeRef.current = activeIndex;
  }, [activeIndex]);

  useEffect(() => {
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  function step(direction: 1 | -1) {
    if (busyRef.current) return;
    const to = activeRef.current + direction;
    if (to < 0 || to > total - 1) return; // nothing beyond the first/last slide

    busyRef.current = true;
    setPendingIndex(to);
    setPhase("exiting");

    window.setTimeout(() => {
      setPhase("entering");
      window.setTimeout(() => {
        activeRef.current = to;
        setActiveIndex(to);
        setPendingIndex(null);
        setPhase("idle");
        busyRef.current = false;
      }, TRANSITION_MS);
    }, TRANSITION_MS);
  }

  // Wheel / touch / keyboard capture — always active (the whole page is the
  // slideshow), preventing default so the browser never scrolls the
  // document itself.
  useEffect(() => {
    if (reduced) return;

    function onWheel(e: WheelEvent) {
      e.preventDefault();
      if (busyRef.current || Math.abs(e.deltaY) < 4) return;
      step(e.deltaY > 0 ? 1 : -1);
    }

    let touchStartY = 0;
    function onTouchStart(e: TouchEvent) {
      touchStartY = e.touches[0].clientY;
    }
    function onTouchMove(e: TouchEvent) {
      e.preventDefault();
    }
    function onTouchEnd(e: TouchEvent) {
      if (busyRef.current) return;
      const dy = touchStartY - e.changedTouches[0].clientY;
      if (Math.abs(dy) < 40) return;
      step(dy > 0 ? 1 : -1);
    }

    function onKey(e: KeyboardEvent) {
      if (busyRef.current) return;
      if (e.key === "ArrowDown" || e.key === "PageDown") {
        e.preventDefault();
        step(1);
      } else if (e.key === "ArrowUp" || e.key === "PageUp") {
        e.preventDefault();
        step(-1);
      }
    }

    window.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("touchstart", onTouchStart, { passive: true });
    window.addEventListener("touchmove", onTouchMove, { passive: false });
    window.addEventListener("touchend", onTouchEnd, { passive: true });
    window.addEventListener("keydown", onKey);

    return () => {
      window.removeEventListener("wheel", onWheel);
      window.removeEventListener("touchstart", onTouchStart);
      window.removeEventListener("touchmove", onTouchMove);
      window.removeEventListener("touchend", onTouchEnd);
      window.removeEventListener("keydown", onKey);
    };
  }, [reduced]);

  // Dot navigation chains single steps (rather than jumping directly) so a
  // skip across multiple slides plays the same exit/enter sequence each
  // step, instead of needing a separate multi-slide-jump animation.
  function jumpTo(target: number) {
    if (busyRef.current || target === activeRef.current) return;
    const direction: 1 | -1 = target > activeRef.current ? 1 : -1;
    function next() {
      if (activeRef.current === target) return;
      if (busyRef.current) {
        window.setTimeout(next, 60);
        return;
      }
      step(direction);
      window.setTimeout(next, TRANSITION_MS * 2 + 40);
    }
    next();
  }

  function visualFor(i: number): SlideVisual {
    if (phase === "idle") {
      if (i === activeIndex) return "shown";
      return i < activeIndex ? "above" : "below";
    }
    const target = pendingIndex as number;
    const direction = target > activeIndex ? 1 : -1;
    if (i === activeIndex) return direction === 1 ? "above" : "below";
    if (i === target) return phase === "entering" ? "shown" : direction === 1 ? "below" : "above";
    return i < activeIndex ? "above" : "below";
  }

  function renderSlide(i: number, visual: SlideVisual, stacked = false) {
    if (i === 0) return <HeroSlide key="hero" visual={visual} stacked={stacked} />;
    if (i === total - 1) return <ClosingSlide key="closing" visual={visual} stacked={stacked} />;
    const entry = entries[i - 1];
    return <ManifestoEntry key={entry.id} entry={entry} visual={visual} stacked={stacked} />;
  }

  function labelFor(i: number) {
    if (i === 0) return "Introduction";
    if (i === total - 1) return "Request access";
    return entries[i - 1].name;
  }

  if (reduced) {
    return (
      <div className={styles.wrapReduced}>
        {Array.from({ length: total }, (_, i) => renderSlide(i, "shown", true))}
      </div>
    );
  }

  const displayIndex = pendingIndex ?? activeIndex;

  return (
    <div className={styles.stagePinned}>
      {Array.from({ length: total }, (_, i) => renderSlide(i, visualFor(i)))}

      <div className={styles.dots} role="tablist" aria-label="Manifesto slides">
        {Array.from({ length: total }, (_, i) => (
          <button
            key={i}
            type="button"
            role="tab"
            aria-selected={i === displayIndex}
            aria-label={`Go to ${labelFor(i)}`}
            className={`${styles.dot} ${i === displayIndex ? styles.dotActive : ""}`}
            onClick={() => jumpTo(i)}
          />
        ))}
      </div>
    </div>
  );
}
