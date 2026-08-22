import StickyNav from "@/components/Hero/StickyNav";
import styles from "./page.module.css";

const QUESTIONS = [
  {
    q: "What is Humboldt?",
    a: "Humboldt is a cross-domain research discovery platform. It indexes 1,500+ papers across biology, economics, physics, and computer science — not by topic or keyword, but by structural mechanism — and surfaces connections between fields that no domain-specific search would find.",
  },
  {
    q: "How do we get access?",
    a: "Request early access. We onboard research teams on a rolling basis and work through a real research challenge with you during the first session.",
  },
  {
    q: "Do we need expertise in other disciplines?",
    a: "No. You describe your problem in the language of your own field. Humboldt handles the translation. Every result comes with enough context to evaluate relevance without needing background in the source discipline.",
  },
  {
    q: "How is Humboldt different from Google Scholar or semantic search?",
    a: "Keyword and semantic search find papers that use similar language. Humboldt finds papers that describe the same mathematical structure — regardless of vocabulary, field, or era. A 1960s thermodynamics result can match a 2010s network economics paper because the underlying dynamics are equivalent.",
  },
  {
    q: "Who uses Humboldt?",
    a: "Research teams, doctoral students, and independent researchers who routinely encounter problems that feel solved — just not in their field. If you suspect that the hard part of your problem has already been worked out somewhere, Humboldt is designed to find it.",
  },
  {
    q: "How does Humboldt find structural equivalences?",
    a: "Each paper is embedded into a vector space that represents its underlying mechanisms — not its surface content. Queries are mapped into the same space. Results are ranked by vector similarity, which captures how closely two descriptions share a causal or mathematical structure, regardless of the words used.",
  },
];

export const metadata = {
  title: "FAQ — Humboldt",
  description: "Frequently asked questions about Humboldt, the cross-domain research discovery platform.",
};

export default function FAQPage() {
  return (
    <>
      <StickyNav />
      <main className={styles.main}>
        <div className={styles.inner}>

          <header className={styles.header}>
            <p className={styles.label}>FAQ</p>
            <h1 className={styles.heading}>Frequently asked<br />questions</h1>
          </header>

          <div className={styles.list}>
            {QUESTIONS.map((item, i) => (
              <div key={i} className={styles.item}>
                <h2 className={styles.question}>{item.q}</h2>
                <p className={styles.answer}>{item.a}</p>
              </div>
            ))}
          </div>

          <div className={styles.footer}>
            <p className={styles.footerText}>
              Still have questions?{" "}
              <a href="/access" className={styles.footerLink}>Request early access</a>
              {" "}and we'll walk you through it.
            </p>
          </div>

        </div>
      </main>
    </>
  );
}
