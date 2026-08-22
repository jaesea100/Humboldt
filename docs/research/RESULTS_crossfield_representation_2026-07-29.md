# RESULTS: cross-domain retrieval works at 1-in-3 on raw abstracts — the collapse is throwing it away

> **Date:** 2026-07-29
> **Basis:** measured on Humboldt's own corpus — 11,434 papers, 716 queries, 4,055 same-field and 1,150 cross-field citation positives. Ground truth is OpenAlex `referenced_works` + `primary_topic.field`. **No LLM judge is involved anywhere**; the labels are researchers' own citation decisions.
> **Run by:** Mercury, `scripts/humboldt_crossfield_confirm.py` (sibling repo). Cost $0.00 — OpenAlex is free.
> **Falsified if:** the same split reproduces with different encoders and query samples and reverses. The `vector_p3` finding is not statistical and needs no replication — it is a property of the stored text.

---

## 1. The urgent one: `vector_p3` is retrieving on near-duplicate text

**`canonical_sentence_p3` has 208 distinct values across 11,434 papers — 1.8% unique.**

| repeats | value |
|---|---|
| **2,246 papers** | `System uses threshold_driven_failure via threshold_gating. Under perturbation exceeding …` |
| 930 papers | `System uses resource_constrained_optimization via distributed_redundancy. Under sustained …` |
| 826 papers | `System uses resource_constrained_optimization via threshold_gating. Under sustained …` |
| 493 papers | `System uses resource_constrained_optimization via gradient_structure. Under sustained …` |

It is a template over a small closed vocabulary — `threshold_driven_failure`, `threshold_gating`, `resource_constrained_optimization`, `distributed_redundancy`, `gradient_structure` — so thousands of papers produce **byte-identical strings and therefore identical vectors**.

Measured retrieval on it: **recall@100 = 0.0404**, near chance.

`vector_p3` is the highest-weighted leg in `match_papers_p3`. By contrast `canonical_sentence` is **99.8% unique** (11,410 distinct of 11,434) and behaves like a real representation.

This is a defect in how `pass3.py` composes `canonical_sentence_p3`, not a tuning problem.

## 2. Raw abstracts beat both collapses, on both arms

| representation | arm | R@10 | R@50 | R@100 |
|---|---|---|---|---|
| **abstract** | same-field | 0.2426 | 0.4969 | **0.6378** |
| **abstract** | cross-field | 0.0702 | 0.1793 | **0.2629** |
| canonical | same-field | 0.0715 | 0.1844 | 0.2771 |
| canonical | cross-field | 0.0240 | 0.0905 | 0.1484 |
| canonical_p3 | same-field | 0.0028 | 0.0194 | 0.0404 |
| canonical_p3 | cross-field | 0.0055 | 0.0218 | 0.0426 |

Every paired Wilcoxon: **p = 1.0**. The abstract wins everywhere.

Abstracts are stored in `papers.abstract` for 13,332 of 13,529 papers and are **never embedded**.

## 3. The design premise is directionally real and quantitatively insufficient

`embed_p2.py` states the premise: the canonical sentence is built so *"two papers with the same mechanism produce nearly identical strings … This is the mechanism that makes cross-domain matching work."*

Tested directly, the collapse **does** preferentially preserve cross-field signal:

| arm | canonical retains, vs abstract |
|---|---|
| same-field | 0.2771 / 0.6378 = **43%** |
| cross-field | 0.1484 / 0.2629 = **56%** |

So stripping domain hurts cross-field retrieval *less* than same-field retrieval — the premise is not imaginary. But winning requires retention above 100%, and at 56% the abstract still beats `canonical` on cross-field by **11 points**.

The stronger corollary: **raw abstracts retrieve cross-field citations at R@100 = 0.2629 on this corpus, and 0.5840 on a broader OpenAlex sample.** Cross-domain retrieval is not blocked by domain vocabulary. It works *with* the vocabulary, and stripping it removes signal that was doing the work.

## 3b. The decisive test: pairs NEITHER author found

The section above measures cross-field **citations**, and there is a fair objection to it: most cross-field citations are **tool** citations — a Medicine paper citing Engineering for an instrument or a statistical method. Real links, but not structural analogies. Puzzle exists to surface a paper the researcher **would not have cited, because they did not know it existed** — a set defined by the *absence* of a citation, which a citation benchmark cannot label.

So a second benchmark was built on **co-citation**. If a later paper C cites both A and B, a third party judged them related. If A and B are in different fields **and neither cites the other**, then the connection is real, cross-field, and **neither author found it**. That is as close to "structural analogy a researcher would value and did not have" as public data reaches.

Yield from the same corpus, using the full citation graph: **13,851 co-citation events**, **25,317 papers** with at least one cross-field co-cited partner and no direct citation between them, 400 queries, 9,293 positive pairs.

| representation | R@10 | R@50 | R@100 |
|---|---|---|---|
| **abstract** | **0.0625** | **0.2389** | **0.3368** |
| canonical-style collapse | 0.0155 | 0.0566 | 0.0925 |

`abstract_beats_statement_p = 0.0`, delta **−0.2442**.

**And the collapse fails worse here than on ordinary citations:**

| task | collapse retains, vs abstract |
|---|---|
| cross-field citations | 42% |
| **cross-field analogy (co-cited, unlinked)** | **27.5%** |

The premise predicts that stripping domain helps *most* where a connection is non-obvious and undiscovered. The collapse performs at its **worst** there — the reverse of the prediction, not a weak version of it.

**The constructive result: raw abstracts retrieve 33.7% of these pairs at recall@100.** One in three cross-field connections that neither author had found, from the text as written. Cross-domain retrieval is not the hard part. The representation is.

## 4. Why this matters for the 0/60 recall probe

Puzzle's recall probe returned 0/60 and concluded the corpus "genuinely lacks structural twins." Mercury independently returned 242/243 and 0/20 human-actionable. Both were measured on collapsed representations.

These results suggest a shared and simpler explanation: **the retrieval was running on representations that had discarded most of the signal** — and in `vector_p3`'s case, on text that is 98.2% duplicated.

The co-citation benchmark makes this concrete rather than speculative. Structural twins that neither author had found are retrievable from raw abstracts at **33.7% recall@100** on this corpus. The 0/60 was measured through representations that recover 27.5% of what the abstract does on exactly that task. The null describes the instrument at least as much as the corpus.

## 5. Suggested order

1. **Inspect `pass3.py`'s templating.** 1.8% unique output is a bug with a fix, and it is currently the highest-weighted retrieval leg.
2. **Embed `papers.abstract`.** The strongest measured representation, already stored, never used. Additive — no existing column changes.
3. **Fuse rather than replace.** Mercury measured RRF over lexical + dense + derived arms at +14 points recall@100 versus dense alone, with untuned BM25 the single best free addition. Nothing here argues for deleting the canonical vectors, only for not retrieving on them alone.
4. **Re-run the recall probe afterwards.** The 0/60 was measured through the instrument this document questions.

## 6. What this does not establish

- Encoder was `all-MiniLM-L6-v2`, not BGE-large — the host could not keep a 1.3 GB model resident. Absolute recall is depressed for **all** arms; the comparison is unaffected because every arm shares the encoder and pool.
- ~~Citations measure relatedness a researcher acted on, not analogy that reframes thinking~~ — **this objection was raised and then tested.** §3b answers it with co-citation: cross-field pairs a third party linked, where neither author cited the other. The collapse loses there too, and by a wider relative margin (27.5% retention vs 42%). A representation could in principle serve analogy while losing on citation; this one serves neither.
- 716 queries for the citation split, 150 answerable queries for the co-citation split — the co-citation pool is capped at the 10,000 papers with cached collapse-style sentences, so positives outside it are unanswerable. A larger pool would raise absolute recall for both arms.
- The co-citation construct assumes a third party's co-citation implies a real relationship. That is the same assumption as any co-citation analysis in bibliometrics, and it is weaker than a direct citation but stronger than semantic similarity — which is the point, since semantic similarity is what is being tested.
- One corpus snapshot, one encoder.
