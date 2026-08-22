import styles from "./EditorialFooter.module.css";

export default function EditorialFooter() {
  return (
    <footer className={styles.footer}>
      <div className={styles.inner}>
        <div className={styles.brand}>
          <span className={styles.wordmark}>HUMBOLDT</span>
          <p className={styles.tagline}>
            All of knowledge is one system.
          </p>
        </div>

        <nav className={styles.links}>
          <div className={styles.linkCol}>
            <p className={styles.colHead}>Explore</p>
            <a href="#" className={styles.link}>All Discoveries</a>
            <a href="#" className={styles.link}>By Field</a>
            <a href="#" className={styles.link}>Cross-Domain Index</a>
          </div>
          <div className={styles.linkCol}>
            <p className={styles.colHead}>Project</p>
            <a href="#" className={styles.link}>Manifesto</a>
            <a href="#" className={styles.link}>About</a>
            <a href="#" className={styles.link}>Request Access</a>
          </div>
        </nav>
      </div>

      <div className={styles.bottom}>
        <p className={styles.legal}>
          © 2026 Humboldt. Inspired by Alexander von Humboldt, who spent his life proving it.
        </p>
        <div className={styles.stats}>
          <span className={styles.stat}><strong>1,500</strong> papers</span>
          <span className={styles.statDivider}>·</span>
          <span className={styles.stat}><strong>3</strong> fields</span>
          <span className={styles.statDivider}>·</span>
          <span className={styles.stat}><strong>847</strong> cross-domain hypotheses identified</span>
        </div>
      </div>
    </footer>
  );
}
