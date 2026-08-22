import styles from "./Marquee.module.css";

// Server component — pure CSS, no JS
const CONTENT =
  "NETWORK ENGINEERING · ECOLOGY · MATERIALS SCIENCE · COGNITIVE SCIENCE · EVOLUTIONARY BIOLOGY · FLUID DYNAMICS · COMPLEXITY THEORY · NEUROSCIENCE · SYSTEMS BIOLOGY · ";

export default function Marquee() {
  return (
    <div className={styles.wrapper} aria-hidden="true">
      <div className={styles.track}>
        {/* Duplicated so the seam is invisible */}
        <span className={styles.content}>{CONTENT}</span>
        <span className={styles.content}>{CONTENT}</span>
      </div>
    </div>
  );
}
