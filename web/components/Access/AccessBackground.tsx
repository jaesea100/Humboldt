import styles from "./AccessBackground.module.css";

// Just the hero's background COLOR, not its decorative treatment — reusing
// the blobs + HCanvas noise-text too made this page look like a modal that
// popped up over the home page instead of a distinct page of its own.
export default function AccessBackground() {
  return <div className={styles.wrap} aria-hidden="true" />;
}
