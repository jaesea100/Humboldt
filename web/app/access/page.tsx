import StickyNav from "@/components/Hero/StickyNav";
import AccessRequest from "@/components/Access/AccessRequest";
import styles from "./page.module.css";

export const metadata = {
  title: "Request Access — Humboldt",
  description: "Request early access to Humboldt.",
};

export default function AccessPage() {
  return (
    <div className={styles.page}>
      <StickyNav />
      <main className={styles.main}>
        <AccessRequest />
      </main>
    </div>
  );
}
