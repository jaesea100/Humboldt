import HCanvas from "./HCanvas";
import StickyNav from "./StickyNav";
import HeroTaglines from "./HeroTaglines";
import styles from "./Hero.module.css";

export default function Hero() {
  return (
    <section className={styles.hero}>
      <div className={styles.blobs} aria-hidden="true">
        <div className={`${styles.blob} ${styles.blobAmber}`} />
        <div className={`${styles.blob} ${styles.blobTeal}`} />
        <div className={`${styles.blob} ${styles.blobGreen}`} />
        <div className={`${styles.blob} ${styles.blobGold}`} />
      </div>

      <div className={styles.canvasWrap}>
        <HCanvas charColor="244,234,216" outsideAlpha={0.02} />
      </div>

      <StickyNav />
      <HeroTaglines />
    </section>
  );
}
