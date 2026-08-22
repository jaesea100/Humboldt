# RESULTS: the fusion weights were wrong, and P3 is the weakest leg

> **Date:** 2026-07-30
> **Question:** what should the fusion weights be, tuned against real ground truth instead of `mech_acc`?
> **Answer:** the raw abstract alone beats the shipped fusion by 35% relative (p = 0.017), and P3 — documented as "core value prop, weighted highest" — is the *weakest* dense leg (p = 0.003 vs baseline), **after** the re-embed fixed its degeneracy.
> **Basis:** measured — `cocitation_weight_sweep.py`, 200 query papers, 9,678-paper pool, 26,692 cross-domain co-citation positives. No LLM judge.
> **Falsified if:** a different query sample, or the truncated top-k server path rather than full-corpus scoring, reverses the sign.

---

## 0. Why the old numbers could not be trusted

`weight_sweep.py` maximised `mech_acc` — whether results share the query's `pass_3.mechanism_family`. But `vector_p3` embeds `canonical_sentence_p3`, which is a pure function of `mechanism_family`. **The objective rewarded the leg that encodes its own answer**, and is maximised by `w_P3 → 1` regardless of retrieval quality. The grid optimum was P3 = 0.70, drifting past the shipped 0.55 — the artefact, visible.

The same circularity invalidates qnorm's evidence: it shipped on "mech 0.807 → 0.907", but qnorm *works* by substituting the family's canonical phrase into the query. Injecting the family label and then measuring family agreement cannot fail.

## 1. The ground truth

Positives are pairs (A, B) where a later paper C cites **both**, A and B are in **different** `papers.domain`, and **neither cites the other**. A human judged them related; it is cross-field by construction; and neither author found it. Built from OpenAlex over Puzzle's own corpus (Mercury's existing set overlapped by only 8/400 queries).

**3,566 query papers, 26,692 positive pairs.**

## 2. Results — recall@100, 200 queries, 9,678-paper pool

| config | recall@10 | recall@100 |
|---|---|---|
| **abstract only** | **0.0248** | **0.1615** |
| best of 200 random weight draws | 0.0255 | 0.1636 |
| `multikind` (P2.25/P3.25/abs.30/lex.20) | 0.0178 | 0.1441 |
| equal fifths | 0.0163 | 0.1401 |
| **baseline 0.45/0.55 (shipped)** | 0.0116 | **0.1194** |
| `causal_max` grid optimum | 0.0150 | 0.1134 |
| P2 only | 0.0142 | 0.1130 |
| **P3 only** | 0.0150 | **0.1038** |
| lexical only | 0.0013 | 0.0578 |

Paired Wilcoxon against the shipped baseline (dense-only configs, so the 13/200 lexical RPC failures cannot contaminate them):

| comparison | Δ recall@100 | better/worse/tied | p |
|---|---|---|---|
| abstract vs baseline | **+0.0421** | 81/67/52 | **0.017** |
| P2 vs baseline | −0.0064 | 53/68/79 | 0.14 |
| P3 vs baseline | **−0.0156** | 40/68/92 | **0.003** |
| **abstract vs P3** | — | — | **0.0003** |

## 3. Three findings

**The shipped weighting is worse than using one leg and deleting the fusion.** 0.1194 → 0.1615, +35% relative, p = 0.017.

**P3 is the weakest dense leg, not the strongest.** `server.py` calls it "the core value prop, weighted highest". It is significantly *below* the baseline it dominates (p = 0.003) and far below the raw abstract (p = 0.0003). Critically this is measured on the **re-embedded, 100%-unique P3** — so it is not the collapse defect. Fixing the degeneracy did not make the domain-neutral space competitive; it revealed that the space itself is the weak one. That is consistent with the co-citation benchmark's earlier arm comparison (abstract recall@10 6.25% vs domain-stripped statement 1.55%).

**Fusion adds nothing here.** 200 random draws on the simplex found nothing meaningfully better than a single leg: 0.1636 vs 0.1615, +1.3%, and the winning draw put **75% of its weight on abstract** anyway. Lee's condition — fusion pays when systems share relevant documents but differ on non-relevant ones — is not met, because four of the five legs are BGE embeddings of overlapping text from one encoder (measured pairwise Spearman 0.61–0.78).

## 4. Caveats, stated plainly

- **The random-search winner is tuned and scored on the same 200 queries**, so 0.1636 is optimistic. `abstract_only` is a fixed config and is not overfit — which is precisely why "a 200-draw search could not beat a fixed single leg by more than noise" is the finding.
- **13 of 200 lexical RPC calls failed** (HTTP error), scoring those queries as all-zero on that leg and biasing `lexical_only` downward. Every comparison in §2's significance table excludes the lexical leg entirely.
- **Scoring is full-corpus**, with no top-k truncation, so these are an *upper bound* on what the live server — which fuses truncated top-k lists — will realise.
- **Absolute recall is low.** 16% recall@100 on cross-domain analogies is a better number than 12%, and it is not a working product.

## 5. What to change

1. **Do not ship the `mech_acc`-derived weights.** They are worse than the simplest possible alternative.
2. **Raise `abstract`, drop `P3` hard.** The measured best config is close to abstract-only; a defensible shipping choice is `abstract ≈ 0.75` with small P2/causal/lexical, matching the winning draw.
3. **Re-validate `QNORM_BLEND` (currently 0.7).** Its evidence is the same circular metric, and its premise — P3 as a category space — expired with the re-embed. Blending 70% of a shared family phrase now dilutes the per-paper signal the re-embed created.
4. **Revisit the architecture claim.** "P3 = domain-neutral mechanism space (core value prop)" is falsified as a *retrieval* claim on this ground truth. The domain-neutral representation may still earn its place in explanation or filtering; it does not earn the highest ranking weight.
