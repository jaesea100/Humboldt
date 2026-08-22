"use client";

import { useEffect, useState } from "react";
import { useTypewriter } from "@/hooks/useTypewriter";
import styles from "./Hero.module.css";

export default function HeroTaglines() {
  const [leftEnabled, setLeftEnabled]   = useState(false);
  const [rightEnabled, setRightEnabled] = useState(false);

  useEffect(() => {
    const t = setTimeout(() => setLeftEnabled(true), 1200);
    return () => clearTimeout(t);
  }, []);

  const { displayed: leftText, cursorOn: leftCursor } = useTypewriter(
    "Science speaks a thousand languages.",
    36,
    leftEnabled,
    () => setRightEnabled(true)
  );

  const { displayed: rightText, cursorOn: rightCursor } = useTypewriter(
    "Humboldt speaks one.",
    36,
    rightEnabled
  );

  return (
    <>
      <p className={`${styles.tagline} ${styles.taglineLeft}`}>
        {leftText}
        {leftCursor && <span className="tw-cursor">|</span>}
      </p>
      <p className={`${styles.tagline} ${styles.taglineRight}`}>
        {rightText}
        {rightCursor && <span className="tw-cursor">|</span>}
      </p>
    </>
  );
}
