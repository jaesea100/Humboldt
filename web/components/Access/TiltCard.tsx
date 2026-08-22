"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import styles from "./TiltCard.module.css";

// Press-and-drag to tilt: the card only rotates while the pointer is held
// down and dragged (like picking it up), not on passive hover. Releasing
// springs it back to resting flat. The underlying technique — pointer
// position normalized to a -1..1 ratio, driving rotateX/rotateY and a glare
// layer via CSS custom properties — is the same one sampled from Simon
// Goellner's pokemon-cards-css / hover-tilt; it's just gated behind
// pointerdown instead of hover. Pointer Events (not separate mouse/touch
// listeners) cover mouse, touch, and pen with one code path, and the drag is
// tracked on window so it keeps following the pointer even once it moves
// outside the card's bounds mid-drag.
export default function TiltCard({ children, className }: { children: ReactNode; className?: string }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const innerRef = useRef<HTMLDivElement>(null);
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  useEffect(() => {
    if (reduced) return;
    const wrap = wrapRef.current;
    const inner = innerRef.current;
    if (!wrap || !inner) return;

    const TILT_MAX = 14; // degrees
    let dragging = false;

    function apply(rx: number, ry: number, scale: number) {
      inner!.style.setProperty("--rx", `${(-ry * TILT_MAX).toFixed(2)}deg`);
      inner!.style.setProperty("--ry", `${(rx * TILT_MAX).toFixed(2)}deg`);
      inner!.style.setProperty("--scale", scale.toFixed(3));
      inner!.style.setProperty("--gx", `${(((rx + 1) / 2) * 100).toFixed(1)}%`);
      inner!.style.setProperty("--gy", `${(((ry + 1) / 2) * 100).toFixed(1)}%`);
    }

    function fromPoint(clientX: number, clientY: number) {
      const rect = wrap!.getBoundingClientRect();
      const rx = Math.max(-1, Math.min(1, ((clientX - rect.left) / rect.width) * 2 - 1));
      const ry = Math.max(-1, Math.min(1, ((clientY - rect.top) / rect.height) * 2 - 1));
      apply(rx, ry, 1.06);
    }

    function reset() {
      inner!.classList.add(styles.settling);
      apply(0, 0, 1);
    }

    function onPointerMove(e: PointerEvent) {
      if (!dragging) return;
      fromPoint(e.clientX, e.clientY);
    }
    function onPointerUp() {
      dragging = false;
      wrap!.classList.remove(styles.dragging);
      reset();
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    }
    function onPointerDown(e: PointerEvent) {
      dragging = true;
      inner!.classList.remove(styles.settling);
      wrap!.classList.add(styles.dragging);
      fromPoint(e.clientX, e.clientY);
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerUp);
    }

    wrap.addEventListener("pointerdown", onPointerDown);
    reset();

    return () => {
      wrap.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    };
  }, [reduced]);

  return (
    <div ref={wrapRef} className={`${styles.wrap} ${className ?? ""}`}>
      <div ref={innerRef} className={`${styles.inner} ${styles.settling} ${reduced ? styles.reduced : ""}`}>
        <div className={styles.glare} />
        {children}
      </div>
    </div>
  );
}
