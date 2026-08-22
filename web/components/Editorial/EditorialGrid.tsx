import Image from "next/image";
import styles from "./EditorialGrid.module.css";
import { GRID, CATEGORIES } from "./data";

export default function EditorialGrid() {
  return (
    <div className={styles.wrapper}>
      {/* Left rail */}
      <aside className={styles.rail}>
        <div className={styles.railSection}>
          <p className={styles.railHeading}>Current Batch</p>
          <p className={styles.railMeta}>
            847 cross-domain hypotheses generated
            <br />
            across 3 fields
          </p>
          <a href="#" className={styles.railCta}>
            Browse all →
          </a>
        </div>

        <div className={styles.railSection}>
          <p className={styles.railHeading}>By Field</p>
          <ul className={styles.railCats}>
            {CATEGORIES.map((cat) => (
              <li key={cat}>
                <a href="#" className={styles.railCatLink}>{cat}</a>
              </li>
            ))}
          </ul>
        </div>

        <div className={styles.railSection}>
          <p className={styles.railHeading}>Early Access</p>
          <p className={styles.railBody}>
            Humboldt is in private beta. Join the list to be notified when we open.
          </p>
          <form className={styles.railForm}>
            <input
              type="email"
              className={styles.railInput}
              placeholder="your@institution.edu"
            />
            <button type="submit" className={styles.railSubmit}>
              JOIN
            </button>
          </form>
        </div>
      </aside>

      {/* Main card grid */}
      <main className={styles.main}>
        <p className={styles.mainLabel}>Recent Cross-Domain Connections</p>
        <div className={styles.grid}>
          {GRID.map((item) => (
            <article key={item.id} className={styles.card}>
              {item.img && (
                <a href="#" className={styles.cardImgWrap}>
                  <Image
                    src={item.img}
                    alt=""
                    width={360}
                    height={200}
                    style={{ objectFit: "cover", width: "100%", height: "100%" }}
                  />
                </a>
              )}
              <div className={styles.cardBody}>
                <p className={styles.cardCategory}>{item.category}</p>
                <h3 className={styles.cardTitle}>
                  <a href="#" className={styles.cardTitleLink}>{item.title}</a>
                </h3>
                <address className={styles.cardFields}>{item.fields}</address>
                <p className={styles.cardExcerpt}>{item.excerpt}</p>
                <p className={styles.cardSimilarity}>
                  <span className={styles.similarityNum}>{item.similarity}</span>
                  {" "}vector similarity
                </p>
              </div>
            </article>
          ))}
        </div>
      </main>
    </div>
  );
}
