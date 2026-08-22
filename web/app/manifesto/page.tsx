import StickyNav from "@/components/Hero/StickyNav";
import ManifestoSlideshow from "@/components/Manifesto/ManifestoSlideshow";
import { ENTRIES } from "@/components/Manifesto/manifestoData";
import styles from "./page.module.css";

export const metadata = {
  title: "Manifesto — Humboldt",
  description:
    "A century of breakthroughs, one shape: structure carried across a border by an outsider. Humboldt makes that crossing a query instead of an accident.",
};

export default function ManifestoPage() {
  return (
    <div className={styles.page}>
      <StickyNav />
      <main className={styles.main}>
        <ManifestoSlideshow entries={ENTRIES} />
      </main>
    </div>
  );
}
