"use client";

import type { ReactNode } from "react";
import { motion } from "framer-motion";
import styles from "./BlurIn.module.css";

interface BlurInProps {
  word: ReactNode;
  className?: string;
  variant?: {
    hidden: { filter: string; opacity: number };
    visible: { filter: string; opacity: number };
  };
  duration?: number;
}

// Same blur-in reveal technique as the shadcn/magic-ui BlurIn primitive,
// restyled with this project's own type system (CSS Modules + the site's
// display serif) rather than Tailwind utility classes, which this repo
// doesn't have installed.
export function BlurIn({ word, className, variant, duration = 1.4 }: BlurInProps) {
  const defaultVariants = {
    hidden: { filter: "blur(14px)", opacity: 0 },
    visible: { filter: "blur(0px)", opacity: 1 },
  };
  const combinedVariants = variant || defaultVariants;

  return (
    <motion.h1
      initial="hidden"
      animate="visible"
      transition={{ duration, ease: [0.16, 1, 0.3, 1] }}
      variants={combinedVariants}
      className={[styles.heading, className].filter(Boolean).join(" ")}
    >
      {word}
    </motion.h1>
  );
}
