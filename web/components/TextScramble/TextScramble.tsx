"use client";

import { useEffect, useRef } from "react";

const CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!<>-_\\/[]{}=+*^?#∇∂∫Δλ≈→←";

interface Props {
  text: string;
  onComplete?: () => void;
  className?: string;
  // frames to hold each scrambled char before the next position resolves
  speed?: number;
}

export default function TextScramble({ text, onComplete, className, speed = 3 }: Props) {
  const elRef = useRef<HTMLSpanElement>(null);
  const rafRef = useRef<number>(0);

  useEffect(() => {
    const el = elRef.current;
    if (!el) return;

    let frame = 0;
    const len = text.length;

    const tick = () => {
      const resolved = Math.min(Math.floor(frame / speed), len);
      let output = text.slice(0, resolved);
      for (let i = resolved; i < len; i++) {
        output += text[i] === " " ? " " : CHARS[Math.floor(Math.random() * CHARS.length)];
      }
      el.textContent = output;
      frame++;
      if (resolved < len) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        el.textContent = text;
        onComplete?.();
      }
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [text, speed, onComplete]);

  return <span ref={elRef} className={className}>&nbsp;</span>;
}
