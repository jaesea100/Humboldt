import Image from "next/image";
import styles from "./EditorialMarquee.module.css";
import { FEATURED, ASIDE } from "./data";

export default function EditorialMarquee() {
  return (
    <section className={styles.marquee}>
      {/* Left — featured discovery, ~55% width */}
      <a href="#" className={styles.featured}>
        <div className={styles.featuredImgWrap}>
          <Image
            src={FEATURED.img!}
            alt=""
            fill
            style={{ objectFit: "cover", objectPosition: "center" }}
            priority
          />
          <div className={styles.featuredOverlay} />
          <div className={styles.featuredText}>
            <p className={styles.featuredCategory}>{FEATURED.category}</p>
            <h2 className={styles.featuredTitle}>{FEATURED.title}</h2>
            <p className={styles.featuredFields}>{FEATURED.fields}</p>
          </div>
        </div>
      </a>

      {/* Right — aside list, ~45% width */}
      <div className={styles.aside}>
        <p className={styles.asideLabel}>Recent Discoveries</p>
        <ul className={styles.asideList}>
          {ASIDE.map((item) => (
            <li key={item.id} className={styles.asideItem}>
              <a href="#" className={styles.asideLink}>
                <p className={styles.asideCategory}>{item.category}</p>
                <h3 className={styles.asideTitle}>{item.title}</h3>
                <address className={styles.asideFields}>{item.fields}</address>
              </a>
            </li>
          ))}
        </ul>
        <a href="#" className={styles.asideCta}>
          See all discoveries →
        </a>
      </div>
    </section>
  );
}
