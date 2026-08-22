"use client";

import { FormEvent, useState } from "react";
import { motion } from "framer-motion";
import styles from "./AccessRequest.module.css";

export default function AccessRequest() {
  const [submitted, setSubmitted] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [activeField, setActiveField] = useState<string | null>(null);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    window.setTimeout(() => {
      setSubmitting(false);
      setSubmitted(true);
    }, 520);
  }

  return (
    <section className={styles.request} aria-labelledby="access-title">
      <header className={styles.hero}>
        <motion.div
          className={styles.heroContent}
          initial={{ filter: "blur(14px)", opacity: 0 }}
          animate={{ filter: "blur(0px)", opacity: 1 }}
          transition={{ duration: 2.8, ease: [0.16, 1, 0.3, 1] }}
        >
        <h1 id="access-title" className={styles.title}>
          Research moves<br />
          when ideas do.
        </h1>
        <p className={styles.heroCopy}>
          Request access to a research tool for following structures across fields.
        </p>
        <a className={styles.heroLink} href="#application">Request access <span aria-hidden="true">↓</span></a>
        </motion.div>
      </header>

      <section className={styles.applicationArea} id="application">
        <div className={styles.context}>
          <p className={styles.contextCopy}>
            A problem in one field often has a useful history in another. Humboldt
            helps you find that history: papers, concepts, and unexpected paths of inquiry.
          </p>
        </div>

        <div className={styles.application}>
          {submitted ? (
            <div className={styles.confirmation} role="status">
              <h2>Thank you.</h2>
              <p>We will be in touch when access is available.</p>
              <button className={styles.textButton} onClick={() => setSubmitted(false)}>
                Submit another request
              </button>
            </div>
          ) : (
            <motion.form
              className={styles.form}
              onSubmit={handleSubmit}
              initial={{ filter: "blur(10px)", opacity: 0 }}
              whileInView={{ filter: "blur(0px)", opacity: 1 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 1.1, ease: [0.16, 1, 0.3, 1] }}
            >
            <label className={`${styles.field} ${activeField === "name" ? styles.fieldActive : ""}`} onFocusCapture={() => setActiveField("name")} onBlurCapture={() => setActiveField(null)}>
              <span>Name</span>
              <input name="name" autoComplete="name" required placeholder="Your name" />
            </label>
            <label className={`${styles.field} ${activeField === "email" ? styles.fieldActive : ""}`} onFocusCapture={() => setActiveField("email")} onBlurCapture={() => setActiveField(null)}>
              <span>Email</span>
              <input name="email" type="email" autoComplete="email" required placeholder="you@institution.edu" />
            </label>
            <label className={`${styles.field} ${activeField === "affiliation" ? styles.fieldActive : ""}`} onFocusCapture={() => setActiveField("affiliation")} onBlurCapture={() => setActiveField(null)}>
              <span>Where do you work or study? <em>Optional</em></span>
              <input name="affiliation" autoComplete="organization" placeholder="Lab, university, studio, or independent" />
            </label>
            <label className={`${styles.field} ${styles.message} ${activeField === "question" ? styles.fieldActive : ""}`} onFocusCapture={() => setActiveField("question")} onBlurCapture={() => setActiveField(null)}>
              <span>What are you trying to connect?</span>
              <textarea name="question" required rows={3} placeholder="A question, a problem, or two fields that should be speaking to each other." />
            </label>

            <button className={`${styles.submit} ${submitting ? styles.submitting : ""}`} type="submit" disabled={submitting}>
              {submitting ? "Sending request" : "Submit request"} <span aria-hidden="true">→</span>
            </button>
            </motion.form>
          )}
        </div>
      </section>
    </section>
  );
}
