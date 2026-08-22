"use client";

import { useEffect, useRef } from "react";
import styles from "./Hero.module.css";

export default function StickyNav() {
  const navRef = useRef<HTMLElement>(null);

  useEffect(() => {
    function onScroll() {
      if (!navRef.current) return;
      if (window.scrollY > 80) {
        navRef.current.classList.add(styles.navScrolled);
      } else {
        navRef.current.classList.remove(styles.navScrolled);
      }
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <nav ref={navRef} className={styles.nav}>
      <a href="/" className={styles.wordmark}>HUMBOLDT</a>
      <div className={styles.navLinks}>
        <a href="/manifesto" className={styles.navLink}>MANIFESTO</a>
        <a href="#about" className={styles.navLink}>ABOUT</a>
        <a href="/faq" className={styles.navLink}>FAQ</a>
        <a href="/access" className={styles.navLink}>REQUEST ACCESS</a>
      </div>
    </nav>
  );
}
