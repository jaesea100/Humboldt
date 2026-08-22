# RESULTS: both ranking interventions failed, and where the boundary actually is

> **Date:** 2026-07-29
> **Question:** `RESEARCH_ranking_for_analogical_retrieval_2026-07-29.md` named two interventions with published prior art and measured effect sizes. Do either fix the ranking problem on our corpus?
> **Answer:** No. Neither. But the *way* they failed locates the boundary precisely.
> **Basis:** measured — 12 labelled GOOD analogies injected into 9,364 real papers from our own corpus, ranked against them, no LLM judge. Total spend $0.0032.
> **Scripts:** `Mercury/scripts/query_expansion_test.py`, `Mercury/scripts/multiaxis_test.py`
> **Falsified if:** a cross-encoder over a wide candidate pool beats these numbers. That is the one direction left untested.

---

## 0. The problem this responds to

Rank correlates with shared vocabulary at ρ = −0.655 (p = 0.021). `cytokine_vs_grid` — an immune cascade against a power-grid cascade, identical causal structure, 6.5% shared vocabulary — ranked **3,497 of 9,364**. The pairs that rank well are the ones needing least help.

---

## 1. Query expansion — the larger lever (+12.2 nDCG on BRIGHT)

| arm | top-1 | top-10 | top-100 | median |
|---|---|---|---|---|
| **baseline** | **2/12** | **4/12** | **9/12** | **50** |
| chain-of-thought | 1/12 | 2/12 | 4/12 | 201 |
| HyDE | 0/12 | 0/12 | 1/12 | 5,954 |

Both worse. HyDE at median 5,954 of 9,364 is indistinguishable from random.

`cytokine_vs_grid` did move: **3,497 → 894** under CoT. But pairs that already worked were wrecked — `ant_foraging` 1 → 739, `natural_selection` 2 → 48. **Expansion helps where the baseline fails and hurts where it succeeds.**

**Why BRIGHT's result did not transfer.** BRIGHT's queries are terse questions; ours are already mechanism descriptions. Expansion there supplies missing reasoning; here it adds redundancy to a signal that was already concentrated.

**HyDE fails structurally, not by tuning.** It generates a hypothetical target document and retrieves with it — which assumes you know what field the answer is in. Analogical retrieval is *defined* by not knowing. Committing to one domain guess moves the query vector decisively into the wrong region, which is worse than staying neutral. This will not show up in any benchmark whose targets share the query's domain.

---

## 2. Multi-axis — the SOLVENT route

First, what our axes actually are (11,470 `pass_2` rows):

| field | distinct | unique |
|---|---|---|
| `causal_summary` | 11,469 | 100.0% |
| `canonical_sentence` | 11,446 | 99.8% |
| `constraints_text` | 11,429 | 99.6% |
| **`mechanism_types`** | **151** | **1.3%** |

Three are real documents. `mechanism_types` carries ~7 bits, so it was tested as a **filter**, not a ranking axis. Note we have no `purpose` field — this is mechanism / conditions / causal-story, not SOLVENT's exact purpose/mechanism split.

| arm | top-1 | top-10 | top-100 | median |
|---|---|---|---|---|
| **abstract (baseline)** | **2/12** | **4/12** | **9/12** | **50** |
| canonical (ships today) | 2/12 | 4/12 | 8/12 | 61 |
| axis_mean | 0/12 | 2/12 | 7/12 | 59 |
| axis_max | 0/12 | 2/12 | 5/12 | 287 |
| axis_rrf | 0/12 | 2/12 | 8/12 | 55 |

**No fusion rule beats a single abstract vector.**

### The filter result that looks like a win and is not

`mech_filter` scored median rank **7**, with **11/11** in the top 100. It ranks a **smaller pool**. Normalised:

| | median percentile |
|---|---|
| abstract, the 11 pairs the filter retained | **0.51%** |
| mech_filter, those same 11 pairs | **0.83%** |

Worse, and it improves percentile on only **2 of 11**. `avalanche_vs_earthquake` goes from rank 4 of 9,364 to "rank 1" of a **4-paper** pool. Deleting the competition is not retrieval.

And it **excluded `cytokine_vs_grid` outright** — the immune and grid decompositions shared no `mechanism_type`, making the target unreachable at any rank. **A mechanism-type filter cannot retrieve the one pair the product exists for.** That is a direct argument against gating retrieval on the ontology label, which is worth knowing independently of this experiment.

---

## 3. The convergence — the most informative number in the run

`cytokine_vs_grid`, baseline rank 3,497:

- CoT query expansion → **894**
- axis_rrf multi-axis → **899**

Two mechanically unrelated interventions — one rewriting the query text with an LLM, one changing the scoring function over stored vectors — recover the same 3.9× and stop **within five ranks of each other**.

That is not tuning noise. It indicates a **floor**: roughly 900 of these 9,364 papers are genuinely closer to the immune-cascade query than the power-grid paper is, under any bi-encoder scoring built on this text. The residual gap is not a ranking rule waiting to be discovered.

---

## 4. Against the research doc's own pre-registration

§5 stated: *if expansion moves `cytokine_vs_grid` into the top 100, the approach is validated; if it does not, the multi-axis route becomes the primary candidate.*

It reached 894 — out of the thousands, but **not** the top 100. So multi-axis became primary by the doc's own rule, and multi-axis then failed as well. The chain is closed. Priority #1 and #3 from that document are both spent.

Priority #2 — **add a lexical arm (BM25)** — remains untested here, and Mercury separately measured RRF over lexical + dense at +14 points recall@100 versus dense alone. It is cheap. But it is still a bag-of-words method being asked to bridge a 6.5%-vocabulary-overlap gap, so expectations should be set accordingly.

---

## 5. What this actually establishes

Four representations have now been measured on the same pairs and the same pool:

1. the fixed `canonical_sentence_p3`
2. raw abstracts
3. LLM query expansion (two variants)
4. multi-axis fusion (three rules) + categorical filter

**All land in the same place.** The 0/60 is a property of **dense bi-encoder retrieval over this corpus**, not of the schema.

Two consequences:

**The blocked backfills are no longer on the critical path.** `vector_abstract`'s remaining 2,106 rows and `reembed_p3.py` both refresh *representations*. Representation is the thing just shown not to be the lever. They are cleanup, not progress.

**The one untested direction with a real mechanism is a cross-encoder over a wide candidate pool.** Every arm above is a bi-encoder: query and document are embedded independently and compared. A cross-encoder reads both together and can attend to structural correspondence rather than lexical proximity — which is what an analogy *is*. It is also the expensive option, and BRIGHT's ceiling (<30 nDCG@10 for everyone) says even that will not be a solved problem.

The honest framing: this is a genuinely hard open research problem, and we have now established that with our own numbers instead of assuming it.
