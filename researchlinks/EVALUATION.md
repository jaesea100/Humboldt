# Evaluation notes

## Current conclusion
The local v2 prototype is an integrity and coverage baseline, not a demonstrated fix for cross-field mechanism matching. It avoids forced mechanism-family labels, preserves source text for inspection, and builds an index with recorded model and source fingerprints. The full abstract similarity ranking is exploratory. A score is not a probability or a verified connection.

## Larger candidate pools

### Blinded ChatGPT reranking of BGE's top three

The frozen large-pool follow-up included all 296 CPR questions and the shared pool of 1,184 candidate papers. The session ChatGPT model saw only a truncated question plus three shuffled titles and short abstract excerpts. It received no paper IDs, fields, labels, BGE scores or ranks, and it reordered only BGE's first three results. All 296 judgments were appended before the answer key was scored.

| Outcome | BGE | ChatGPT reranking | Paired difference | Field-clustered 95% CI | Two-sided field p |
|---|---:|---:|---:|---:|---:|
| MRR, primary | 0.3691 | 0.4732 | +0.1042 | +0.0813 to +0.1277 | 0.000000119 |
| Hit@1, secondary | 61/296 (20.6%) | 115/296 (38.9%) | +18.2 points | +14.5 to +22.1 points | 0.000000119 |

The designated target moved upward for 61 questions, downward for 4, and stayed at the same rank for 231. Hit@3 remained 136/296 by construction; Hit@10 remained 204/296 and Hit@50 remained 268/296 because candidates below third were not moved. The MRR gain is 28.2% relative to BGE. This establishes a statistically significant ordering improvement at reranking depth three under the larger retrieval pool, but not improved recall: the intervention cannot recover a target absent from BGE's top three.

On this identical pool, ChatGPT also exceeded every saved alternative baseline descriptively and in field-clustered exploratory comparisons. Holm adjustment covers the 12 MRR and Hit@1 contrasts below; every adjusted p-value was 0.000000358 or smaller.

| Method | MRR | Hit@1 |
|---|---:|---:|
| ChatGPT reranking | 0.4732 | 115/296 |
| BGE | 0.3691 | 61/296 |
| Structured reranking | 0.3628 | 60/296 |
| TF-IDF | 0.3011 | 53/296 |
| SPECTER2 | 0.2628 | 36/296 |
| Equal reciprocal-rank fusion | 0.1533 | 23/296 |
| Frozen problem-and-method ranker | 0.0760 | 12/296 |
| Fitted title control | 0.0009 | 0/296 |

The protocol, blinded packets, answer key, append-only rankings, field-clustered analysis, baseline comparisons and per-question ranks are in `data/CPR/replication/chat_large_pool/`. The runners are `cpr_chat_large_pool.py` and `compare_chat_large_pool.py`; existing artifacts are protected against changes. Other papers in the pool are unjudged and may be relevant, and the CPR training questions may have appeared in model pretraining. A genuinely new benchmark and larger reranking depths remain necessary before production claims.

**Keep BGE for search.** The four-choice advantage reversed when each question searched all 1,184 papers pooled from the same 296 questions. This is a change in candidate pool on reused questions. It does not estimate accuracy on the full Humboldt corpus or the official CPR evaluation.

| Method | Target ranked first | Target in top 10 | Target in top 50 | Median rank |
|---|---:|---:|---:|---:|
| Full BGE | 61 | 204 (68.9%) | 268 | 4 |
| TF-IDF | 53 | 157 (53.0%) | 204 | 9 |
| Equal reciprocal rank fusion | 23 | 94 (31.8%) | 246 | 24 |
| Problem and method ranker | 12 | 39 (13.2%) | 91 | 143 |
| Fitted title control | 0 | 0 (0%) | 0 | 1,175 |

On the primary outcome BGE led by 55.7 percentage points (paired field bootstrap 95% CI 49.5–61.5, two-sided field sign-flip p = 0.0000000298). Every field favored BGE, although one field has only one question. All three frozen models reproduced their earlier four-choice metrics exactly when restricted to those candidates. The fitted title control rewards low topical overlap. Its collapse is consistent with a shortcut specific to the distractor mix. Each question has just one designated target. Additional candidates are unjudged and may include relevant work, same-field papers and later publications.

### Reordering BGE’s first ten

The exploratory second stage kept membership fixed and reordered just ten results. On 296 questions it moved first place from 61 to 24 correct (−12.5 points, 95% CI −17.3 to −7.4, Holm p = 0.00039). On the earlier 104 questions with a separate pool of 416 papers it moved first place from 23 to 8 (−14.4 points, 95% CI −25.0 to −4.8, Holm p = 0.0172). Holm correction covers the four first-place and reciprocal-rank comparisons across these two samples.

The scripts are `cpr_large_pool.py` and `cpr_shortlist.py`. Saved ranks, paired intervals and tests are in `data/CPR/replication/large_pool.json` and `data/CPR/replication/shortlist.json`. Both scripts preserve existing outputs. Future experiments should train and validate on realistic candidate sets with several types of distractors and keep a separate final pool.

## Published analogy baseline

[Chan et al., SOLVENT, Study 1, Table 3](https://josephcc.com/static/papers/53236685/paper.pdf) compares ranked unordered pairs across 50 social computing papers. A researcher curated 259 known analogies with some model assistance. The random expected share is 21.14%. Unlisted pairs may include genuine analogies.

Run `../Puzzle/venv/bin/python solvent_published.py` from the project directory. The app encoder scores full abstracts offline on CPU. The report in `data/SOLVENT/published_comparison.json` records all 1,225 pairs. The published columns below are transcribed reference scores. The last uses human annotations. We round pair counts down and record ceiling sensitivity because the paper reports percentages. This public comparison uses all prior development and reserved SOLVENT records. Retire that internal split for future claims.

| Top fraction | Known / selected | Humboldt | Published All Words | Published Purpose + Mechanism |
|---|---:|---:|---:|---:|
| 1% | 11 / 12 | 91.7% | 67% | 92% |
| 2% | 22 / 24 | 91.7% | 67% | 92% |
| 5% | 37 / 61 | 60.7% | 46% | 73% |
| 10% | 57 / 122 | 46.7% | 37% | 50% |
| 15% | 74 / 183 | 40.4% | 35% | 40% |
| 20% | 87 / 245 | 35.5% | 31% | 36% |
| 25% | 101 / 306 | 33.0% | 29% | 34% |

The ordering against All Words holds with either rounding rule. This is global pair selection within a small field. The 1% result covers just 11 of 259 known analogies and cannot be read as per-query accuracy or cross-field performance.

## Development probes
- **CSFCube method relevance:** 8 fold1-dev queries with expert-adjudicated supplied pools; BGE full abstract averaged nDCG@20 0.3958 and P@10 (grade >=2) 0.2500. Lexical-cue BGE averaged 0.3288 and 0.1875, with cue fallback for 479 of 938 unique documents. `data/CSFCube/bge_fold1_dev_results.json` contains per-query results. This is a tiny within-pool, mainly ML/NLP method-relevance test, not cross-field causal analogy or corpus recall. The nine fold1-test queries were evaluated separately below. Source: https://github.com/iesl/CSFCube (CC BY-NC 4.0).
- **ScholarCatalyst:** on 32 author-labeled projects from the released core queries, within supplied positives and topical hard negatives, full BGE achieved mean reciprocal rank 0.5519 and pairwise accuracy 0.4396; cue BGE 0.5616 and 0.4794; a cached MS MARCO cross-encoder 0.5203 and 0.4516. This was a development subset, not corpus-wide recall, paper-to-paper matching, or causal structure; 175 projects were held back in this project. `data/ScholarCatalyst/closed_pool_dev_results.json`. Source: https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst (CC BY-NC 4.0).
- **Synthetic reranking:** among 12 injected GOOD twins, the abstract baseline found 9 in the top 100 and cross-encoder reranking found 8; only 11 targets entered its top-1,000 candidate pool. The examples are synthetic, with no judged negatives, so this is not real-paper accuracy. `crossencoder_probe.log`.
- **CPR-Dataset:** only 52 of 10,573 train rows had both supplied source and positive abstracts plus at least three supplied negative abstracts. A 26-query TF-IDF diagnostic gave cue pairwise 0.6818 vs full 0.6304, but the set is severely license-selected, uses reduced pools and LLM/citation-derived labels, and is not the site encoder. It does not justify promoting cue ranking. `data/CPR/tfidf_subset_dev_results.json`. The other 26 eligible rows and official eval remain reserved. Source: https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset
- **CHIMERA cue coverage:** on 167 annotated train links, current lexical excerpts included both annotated endpoints in 7; a provisional wider keyword list reached 49 but also selected excerpts for 154 of 195 irrelevant abstracts. Endpoint presence is not relation correctness or precision. No expanded cue was promoted. `data/CHIMERA/cue_train_results.json`. Source: https://aclanthology.org/2026.acl-long.85/

These probes have different targets and populations, and should not be combined as if they were one benchmark. None demonstrates that non-obvious structural analogies are reliably surfaced. Earlier Puzzle reports also found 0/60 structural-twin retrieval across several interventions; citation proxies alone did not establish novel analogies.

## Locked CSFCube method test

The existing frozen run in `data/CSFCube/bge_fold1_test_locked.json` used nine expert-adjudicated pools. Full abstracts beat cue excerpts on nDCG@20 for 7 of 9 queries. The mean difference was +0.0542. Two queries had zero grade ≥2 hits in the first ten for both methods. The small sample and supplied pools limit generalization to open-ended search.

Of 1,185 unique documents, 595 needed fallback text for cues. The encoder truncated 11 full inputs and one cue input. The JSON preserves their IDs and model fingerprints. Keep this split closed to tuning.

| Query | Pool | Grade ≥2 | Full nDCG@20 | Cue nDCG@20 | Full P@10 | Cue P@10 |
|---|---:|---:|---:|---:|---:|---:|
| 5052952 | 98 | 2 | 0.3382 | 0.5022 | 0.0000 | 0.0000 |
| 10010426 | 253 | 8 | 0.1389 | 0.1492 | 0.0000 | 0.0000 |
| 102353905 | 107 | 14 | 0.6134 | 0.4875 | 0.7000 | 0.5000 |
| 174799296 | 100 | 2 | 0.6795 | 0.6109 | 0.1000 | 0.1000 |
| 1198964 | 250 | 4 | 0.4854 | 0.3628 | 0.1000 | 0.1000 |
| 53080736 | 107 | 6 | 0.6859 | 0.5885 | 0.4000 | 0.3000 |
| 1936997 | 103 | 7 | 0.4814 | 0.4366 | 0.3000 | 0.3000 |
| 80628431 | 104 | 8 | 0.4714 | 0.3689 | 0.2000 | 0.3000 |
| 53082542 | 96 | 12 | 0.4150 | 0.3147 | 0.4000 | 0.2000 |
| Mean |  |  | 0.4788 | 0.4246 | 0.2444 | 0.2000 |

## Next checks

Use published judgments as the primary evaluation. The local review page is optional and has no role in scoring. The next cross-field comparison is [CPR-eval](https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset). It includes 1,300 research problems across 26 fields, each with 151 candidates. Reconstruct missing licensed texts before reporting official Recall@1/5/10 and MRR@10. Citation-based transfer is a proxy. [ScholarCatalyst](https://arxiv.org/abs/2610.02202) separately measures whether authors judged papers helpful. Neither substitutes for direct mechanism judgments.

## Full abstract versus TF-IDF

On the same eight CSFCube development queries BGE won seven by nDCG@20, averaging 0.3958 versus 0.3192 for full-text TF-IDF on abstracts. The locked test above used a different comparator.

For SOLVENT, the CPU run of `solvent_bge_dev_probe.py --device cpu` used the same 50 papers and 25 development queries as `data/SOLVENT/tfidf_dev_results.json`. One query lacked known positives. Over 24 evaluable queries, BGE averaged 35.73% known recall@10 versus 33.19% for TF-IDF, with 9 wins, 9 ties and 6 losses. No BGE inputs were truncated. See `data/SOLVENT/bge_dev_results.json`. The labels are partly model-assisted, missing pairs are unlabeled, and queries share candidates. This small within-domain difference cannot establish a cross-field advantage.

## Optional cross-field pilot

Seed 20261221 selects three records per source field across 13 fields. Each source contributes the first eligible result from BGE and from scikit-learn TF-IDF with English stop words and sublinear term frequency on the same abstract snapshot. The publisher filter is off for both. One shared pick leaves 77 shuffled cards, 29 with a possible 1,500-character cutoff. All 39 BGE selections matched the in-process API. A label difference alone does not establish that two topics are distant.

The primary descriptive outcome is the number of explicit shared-mechanism Yes ratings out of 39 per method. Report useful transfer separately. Show unclear counts and paired Yes versus No disagreements. Do not infer absence from unclear answers. This pilot concerns the first result only and weights fields equally. No human results have been collected.

A post-generation inspection found publisher navigation text in 64 records. These records appeared in 49 BGE cross-field top-20 lists and zero first positions. The optional filter returned 20 unflagged candidates on all 49 affected searches. Two TF-IDF first picks in the pilot were flagged. Keep the original pilot unchanged and treat the marker check as exploratory.

## CPR training diagnostics

The [CPR dataset](https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset) uses citation-derived transfer labels with model-assisted filtering. Only 36,607 of 103,338 local train records include abstracts. This availability filter can skew both diagnostics. The official 1,300-query evaluation with 151 candidates per query remains unscored. Its runner has been checked on synthetic data only.

**Paper to paper.** On the existing 26 development queries (175 documents), full abstract BGE ranked the positive first on 5/26 versus 9/26 for full TF-IDF. Random expectation averaged 18.1% over variable pool sizes. BGE won 46.3% of positive-versus-negative comparisons versus 63.0% for TF-IDF. Cue-only BGE reached 53.7% versus 68.2% for cue TF-IDF. Nine full inputs and two cue inputs exceeded the model token limit. These numbers use the same query IDs and available candidates in both files. See `data/CPR/bge_subset_dev_results.json` and `data/CPR/tfidf_subset_dev_results.json`. The 26 additional reserved query IDs remain unused.

**Problem to paper.** `cpr_balanced.py` excludes the prior 52 query IDs and chooses four training questions per field by deterministic hash ordering. Each positive competes against one available paper per distractor stratum, with 416 distinct candidates. Both methods receive the same question and candidate title plus abstract. TF-IDF uses candidate-only IDF, English stop words and sublinear term frequency. BGE uses normalized cosine with the cached model on CPU. Scores tied within 1e-7 receive fractional credit. See `data/CPR/balanced_train_results.json`.

| Measure | BGE | TF-IDF | Random expectation |
|---|---:|---:|---:|
| First place | 26.0% | 21.4% | 25% |
| Mean reciprocal rank | 0.541 | 0.495 | 0.521 |
| Positive beats query-side distractor | 35.6% | 31.7% | 50% |
| Positive beats positive-side distractor | 52.9% | 43.8% | 50% |
| Positive beats other distractor | 76.0% | 63.5% | 50% |

BGE picked 27/104 versus 26 expected randomly. TF-IDF had 22 outright wins and one four-way tie. The observed BGE advantage of 4.6 percentage points has a descriptive paired field bootstrap interval of −5.8 to +15.4 points (resample 26 field means with replacement 20,000 times, NumPy default_rng seed 20261221, percentile 2.5 and 97.5). This reflects variability across the sampled fields, not official benchmark uncertainty. Of 416 candidate inputs, 35 exceeded 512 tokens. Restricting to the 78 questions free of truncation yielded 26.9% versus 21.8% in a post hoc check.

The weakest comparison is against query-side distractors. For the next experiment, keep BGE as a baseline and test whether explicitly representing the problem and method improves this comparison on disjoint questions. Do not promote a new ranking based on this sample alone.

## Frozen problem and method comparison

The earlier 104 CPR train questions supplied the fitting examples. The next 104 questions covered 26 fields, with no source or candidate IDs shared across sets. These are four-choice questions selected for abstract availability from the training release. This comparison does not estimate accuracy on the official CPR evaluation or the full Humboldt index.

| Ranking | Correct first | Beats same-topic distractor | Beats other-stratum distractor |
|---|---:|---:|---:|
| Full BGE | 25/104 | 32.7% | 67.3% |
| Fitted title only | 29/104 | 68.3% | 41.3% |
| Fitted title, problem and method | 34/104 | 62.5% | 55.8% |

The primary gain versus BGE was 8.7 percentage points (paired field bootstrap 95% interval −4.8 to +22.1). The same-topic comparison improved by 29.8 points (+16.3 to +43.3), but title alone also improved that comparison. The new model lost ground on other distractors. The first-place interval includes zero, so keep the experimental ranker out of live search. BGE truncated 31 inputs. Method excerpts can overlap problem excerpts.

See data/CPR/transfer_lock.json for the frozen rule and data/CPR/transfer_results.json for per-question outcomes. The restartable CPU runner resume_transfer.py uses the saved split and weights and reads the existing report when complete.

## Paired significance tests

### Independent replication on unused CPR training questions

**Primary result.** The new ranker placed the labeled paper first 101/296 times (34.1%, 95% CI 27.1–41.1%) versus 65/296 for BGE (22.0%, 95% CI 17.6–26.2%). The paired difference was +12.2 percentage points (95% CI +3.9 to +20.2, two-sided p = 0.0127). The title-only control scored 83/296 (28.0%). Its gap from the new ranker was inconclusive. These results support the combined ranker over BGE on these pools, but cannot isolate a mechanism-specific advantage. BGE truncated 103 of 1,480 inputs. Live search remains unchanged.

The frozen problem-and-method ranker and full-abstract BGE chose among the same four papers per question. The primary outcome was correct first choice. The new ranker gained 87 correct answers and lost 51 relative to BGE. The remaining 158 decisions had matching correctness. As a sensitivity check, the question-level exact McNemar test gave p = 0.00275 under independent questions.

The 296 unused questions were selected before scoring, with up to 12 per field. Computer science supplied 7 and physics and astronomy supplied 1. Each of the remaining 24 fields supplied 12. The sample depends on available abstracts. The official 151-candidate CPR test remains unscored. Performance on these four-choice pools cannot establish corpus-wide retrieval quality.

All scores and differences below are multiplied by 100. Differences in rates are percentage points. Intervals are pointwise paired 95% percentile intervals from 20,000 draws with seed 20261221. The CPR problem tests resample 26 fields as intact groups, weighting questions equally. The two-sided sign-flip test swaps methods jointly within a field and assumes exchangeability under the null. The independent random-guess comparison uses the exact binomial test. Each sample has one primary test and a Holm correction across the 12 remaining comparisons. Confidence limits and adjusted tests can disagree because they use different procedures.

Top1 measures first place, rr is reciprocal rank, and pairwise is the share of individual distractors beaten. The q_side, pos_side and other columns in the data identify distractors by their CPR categories. The title control uses the fitted MiniLM title features alone.

| Comparison | Outcome | N | First | Second | Difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| Transfer vs bge | top1 | 296 | 34.12 | 21.96 | +12.16 [+3.86, +20.19] | 0.0127 | — |
| Transfer vs bge | rr | 296 | 59.40 | 51.01 | +8.39 [+3.24, +13.44] | 0.0056 | 0.0507 |
| Transfer vs bge | pairwise | 296 | 60.14 | 50.68 | +9.46 [+3.63, +15.28] | 0.0062 | 0.0507 |
| Transfer vs bge | q_side | 296 | 67.91 | 29.39 | +38.51 [+29.65, +47.31] | <0.0001 | <0.0001 |
| Transfer vs bge | pos_side | 296 | 55.41 | 54.39 | +1.01 [-6.84, +8.64] | 0.8685 | 0.8685 |
| Transfer vs bge | other | 296 | 57.09 | 68.24 | -11.15 [-19.31, -3.10] | 0.0172 | 0.1206 |
| Transfer vs title | top1 | 296 | 34.12 | 28.04 | +6.08 [-1.69, +14.14] | 0.1845 | 0.5536 |
| Transfer vs title | rr | 296 | 59.40 | 55.29 | +4.11 [-0.60, +8.86] | 0.1119 | 0.5101 |
| Transfer vs title | pairwise | 296 | 60.14 | 55.29 | +4.84 [-0.43, +10.23] | 0.1020 | 0.5101 |
| Transfer vs title | q_side | 296 | 67.91 | 75.68 | -7.77 [-14.09, -1.28] | 0.0399 | 0.2395 |
| Transfer vs title | pos_side | 296 | 55.41 | 51.35 | +4.05 [-3.22, +11.38] | 0.3377 | 0.6754 |
| Transfer vs title | other | 296 | 57.09 | 38.85 | +18.24 [+10.71, +25.86] | 0.0001 | 0.0014 |
| Transfer vs independent random guesses | top1 | 296 | 34.12 | 25.00 | +9.12 [+2.15, +16.07] | 0.0005 | 0.0046 |

### Earlier 104-question sample

| Comparison | Outcome | N | First | Second | Difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| Transfer vs bge | top1 | 104 | 32.69 | 24.04 | +8.65 [-4.81, +22.12] | 0.2940 | — |
| Transfer vs bge | rr | 104 | 58.41 | 52.40 | +6.01 [-2.80, +15.07] | 0.2156 | 1.0000 |
| Transfer vs bge | pairwise | 104 | 58.33 | 51.28 | +7.05 [-3.85, +18.59] | 0.2651 | 1.0000 |
| Transfer vs bge | q_side | 104 | 62.50 | 32.69 | +29.81 [+16.35, +43.27] | 0.0003 | 0.0041 |
| Transfer vs bge | pos_side | 104 | 56.73 | 53.85 | +2.88 [-12.50, +19.23] | 0.8183 | 1.0000 |
| Transfer vs bge | other | 104 | 55.77 | 67.31 | -11.54 [-25.00, +2.88] | 0.1565 | 1.0000 |
| Transfer vs title | top1 | 104 | 32.69 | 27.88 | +4.81 [-5.77, +15.38] | 0.4793 | 1.0000 |
| Transfer vs title | rr | 104 | 58.41 | 54.57 | +3.85 [-2.08, +9.94] | 0.2452 | 1.0000 |
| Transfer vs title | pairwise | 104 | 58.33 | 53.53 | +4.81 [-1.60, +11.54] | 0.2059 | 1.0000 |
| Transfer vs title | q_side | 104 | 62.50 | 68.27 | -5.77 [-13.46, +1.92] | 0.2437 | 1.0000 |
| Transfer vs title | pos_side | 104 | 56.73 | 50.96 | +5.77 [-3.85, +16.35] | 0.3743 | 1.0000 |
| Transfer vs title | other | 104 | 55.77 | 41.35 | +14.42 [+2.88, +25.00] | 0.0303 | 0.3338 |
| Transfer vs independent random guesses | top1 | 104 | 32.69 | 25.00 | +7.69 [-0.96, +17.31] | 0.0884 | 0.8843 |

### ScholarCatalyst development check

The same frozen transfer model ranked 32 existing author-labeled pools. Raw refers to full-text BGE with a retrieval prompt, cue to BGE on excerpts, and cross to a cross-encoder. We reused the original baseline scores. The nine comparisons form one exploratory family.

| Comparison | Outcome | N | First | Second | Difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| Transfer vs raw | rr | 32 | 56.07 | 55.19 | +0.88 [-16.91, +18.52] | 0.9242 | 1.0000 |
| Transfer vs raw | ndcg5 | 32 | 40.89 | 35.83 | +5.07 [-10.30, +19.70] | 0.5187 | 1.0000 |
| Transfer vs raw | pairwise | 32 | 54.54 | 43.96 | +10.57 [-4.87, +25.29] | 0.1852 | 1.0000 |
| Transfer vs cue | rr | 32 | 56.07 | 56.16 | -0.09 [-18.05, +17.71] | 0.9926 | 1.0000 |
| Transfer vs cue | ndcg5 | 32 | 40.89 | 36.74 | +4.15 [-11.24, +18.75] | 0.5968 | 1.0000 |
| Transfer vs cue | pairwise | 32 | 54.54 | 47.94 | +6.59 [-8.24, +20.60] | 0.3834 | 1.0000 |
| Transfer vs cross | rr | 32 | 56.07 | 52.03 | +4.04 [-14.56, +21.93] | 0.6709 | 1.0000 |
| Transfer vs cross | ndcg5 | 32 | 40.89 | 34.55 | +6.34 [-9.15, +20.78] | 0.4194 | 1.0000 |
| Transfer vs cross | pairwise | 32 | 54.54 | 45.16 | +9.37 [-5.96, +23.69] | 0.2321 | 1.0000 |

### Earlier model comparisons

These 21 exploratory comparisons use stored per-query scores and a single Holm family. They do not evaluate the new ranker. Except for the field-balanced CPR problem sample, these and ScholarCatalyst resample queries individually. Shared candidate pools can create dependence. Published SOLVENT aggregate percentages lack the original paired rankings for a direct paired significance test. CHIMERA measures excerpt coverage, a different task.

| Comparison | Outcome | N | First | Second | Difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| SOLVENT · BGE vs TF-IDF | known_recall_at_10 | 24 | 35.73 | 33.19 | +2.53 [-3.22, +8.85] | 0.4509 | 1.0000 |
| SOLVENT · TF-IDF cues vs full | known_recall_at_10 | 24 | 29.30 | 33.19 | -3.89 [-9.00, +0.53] | 0.1340 | 1.0000 |
| SOLVENT · Annotated mechanism vs full | known_recall_at_10 | 24 | 27.17 | 33.19 | -6.03 [-14.00, +2.20] | 0.1705 | 1.0000 |
| CSFCube · dev BGE vs TF-IDF | ndcg20 | 8 | 39.58 | 31.92 | +7.66 [+3.44, +12.11] | 0.0156 | 0.2812 |
| CSFCube · dev BGE vs TF-IDF | p10_ge2 | 8 | 25.00 | 16.25 | +8.75 [+0.00, +18.75] | 0.2500 | 1.0000 |
| CSFCube · dev BGE full vs cue | ndcg20 | 8 | 39.58 | 32.88 | +6.70 [+1.05, +12.87] | 0.0625 | 0.8125 |
| CSFCube · dev BGE full vs cue | p10_ge2 | 8 | 25.00 | 18.75 | +6.25 [-1.25, +13.75] | 0.2500 | 1.0000 |
| CSFCube · locked BGE full vs cue | ndcg20 | 9 | 47.88 | 42.46 | +5.42 [-0.97, +10.16] | 0.1211 | 1.0000 |
| CSFCube · locked BGE full vs cue | p10_ge2 | 9 | 24.44 | 20.00 | +4.44 [-1.11, +11.11] | 0.3750 | 1.0000 |
| CPR paper · BGE vs TF-IDF full | pairwise | 26 | 46.30 | 63.04 | -16.74 [-28.48, -6.54] | 0.0039 | 0.0820 |
| CPR paper · BGE vs TF-IDF full | top1 | 26 | 19.23 | 34.62 | -15.38 [-30.77, -3.85] | 0.1250 | 1.0000 |
| CPR paper · BGE vs TF-IDF full | rr | 26 | 41.22 | 55.69 | -14.46 [-24.94, -5.53] | 0.0049 | 0.0977 |
| CPR paper · BGE vs TF-IDF cue | pairwise | 26 | 53.74 | 68.18 | -14.45 [-27.32, -1.86] | 0.0345 | 0.5527 |
| CPR paper · BGE vs TF-IDF cue | top1 | 26 | 23.08 | 50.00 | -26.92 [-46.15, -7.69] | 0.0391 | 0.5859 |
| CPR paper · BGE vs TF-IDF cue | rr | 26 | 46.28 | 63.85 | -17.57 [-31.67, -3.93] | 0.0249 | 0.4231 |
| CPR fit sample · BGE vs TF-IDF | top1 | 104 | 25.96 | 21.39 | +4.57 [-5.77, +15.38] | 0.4793 | 1.0000 |
| CPR fit sample · BGE vs TF-IDF | pairwise | 104 | 54.81 | 46.31 | +8.49 [+0.64, +16.19] | 0.0511 | 0.7155 |
| CPR fit sample · BGE vs TF-IDF | rr | 104 | 54.09 | 49.49 | +4.60 [-2.06, +11.21] | 0.1925 | 1.0000 |
| CPR fit sample · BGE vs TF-IDF | q_side | 104 | 35.58 | 31.73 | +3.85 [-8.65, +16.35] | 0.6039 | 1.0000 |
| CPR fit sample · BGE vs TF-IDF | pos_side | 104 | 52.88 | 43.75 | +9.13 [-1.92, +20.19] | 0.1558 | 1.0000 |
| CPR fit sample · BGE vs TF-IDF | other | 104 | 75.96 | 63.46 | +12.50 [+5.29, +19.71] | 0.0051 | 0.0977 |

### Reproduction

Use the project Python environment. Run `cpr_replication.py` to create or resume the fixed sample, then `significance.py`, `scholar_transfer_check.py`, `benchmark_intervals.py` and `significance_report.py`. Split and weight checks protect the frozen comparison. Raw per-query results and confidence bounds are in `data/CPR/replication/results.json`, `data/CPR/significance.json`, `data/ScholarCatalyst/transfer_check.json` and `data/legacy_intervals.json`.

## Blinded CPR official-eval top-10 reranking

The frozen primary test used 130 official CPR evaluation questions, balanced at five questions in each of 26 fields. Eligibility required a released abstract for the designated target and at least ten released-abstract negatives in every official stratum. Selection used SHA256 ordering and no retrieval outcomes. Each pool contained 31 papers. BGE-large-en-v1.5 ranked the pool, and the session ChatGPT model blindly reordered only its first ten using shuffled titles and abstract excerpts. It saw no labels, IDs, fields, scores, ranks or rationales. All judgments were append-only and committed before scoring.

| Outcome | BGE | Chat reranking | Paired difference | Field-clustered 95% interval | Exact two-sided p |
|---|---:|---:|---:|---:|---:|
| MRR@10, primary | 0.1485 | 0.2431 | +0.0945 | +0.0489 to +0.1437 | 0.000397 |
| Hit@1, secondary | 14/130 | 28/130 | +10.8 points | +4.6 to +16.9 points | 0.00439 |

Hit@5 rose from 23/130 to 36/130. Hit@10 remained 39/130 by construction. The target improved on 21 questions, worsened on 3 and was unchanged on 106. Inference resampled intact fields for confidence intervals and used exact sign flips across the 26 fields.

This confirms a statistically significant improvement in ordering within a realistic, larger reranking depth on genuinely held-out official questions. It does not improve or test recall beyond the BGE top ten. The released-abstract requirement creates an availability-selected subset; only one target is judged per question; and model-pretraining independence cannot be guaranteed. Code and frozen artifacts are in `cpr_chat_official.py` and `data/CPR/official/chat_top10/`.

## Chat model reranking on ScholarCatalyst

The session model reordered BGE's first three papers for each of the 175 previously evaluated projects. All other positions were fixed. A packet showed the first 245 characters of the research question, three shuffled titles and up to 165 characters of a keyword-selected sentence per paper. Scores, rank, labels and rationales were omitted. The instruction asked for transferability of a method, mechanism or insight under the problem's constraints. No external inference service was called. The output was one ordering per project, collected in batches before scoring. This is a single chat-based evaluation, not an automated model integration.

| Outcome | BGE | Chat reranking | Paired difference | 95% interval | Two-sided p |
|---|---:|---:|---:|---:|---:|
| Mean reciprocal rank, primary | 0.5206 | 0.5673 | +0.0467 | +0.0086 to +0.0857 | 0.0197 |
| Author inspiration first, descriptive | 63/175 | 76/175 | +7.4 points | +1.1 to +14.3 points | 0.0410 |

The first author-identified inspiration rose on 30 projects, fell on 14 and stayed at the same rank on 131. The reranker gained 24 first-place hits and lost 11. The primary test uses paired project resampling (20,000 draws) and two-sided sign swaps (200,000 draws, p = 0.01947). The table reports the exact swap check and exact McNemar check. Intervals and p-values are nominal. Prior algorithm comparisons used this sample, and some authors or papers could recur. A fragment of the first project's label record had appeared earlier in the session. Removing it leaves the primary gain at +0.0469. The observed gain does not establish performance on unseen projects, larger pools, or verified mechanistic transfer.

Run `../Puzzle/venv/bin/python blind_llm.py score` to reproduce the scores from the stored orderings in `data/scientific/llm`. The scorer verifies the packets against the source data and the BGE metrics against the prior run. Reproducing the scores does not regenerate the chat judgments.

## Blinded CPR transfer check for chat reranking

On 91 previously unused questions in 24 fields of [CPR train](https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset), the session chat model improved mean reciprocal rank from 0.5192 to 0.7903. The paired gain was 0.2711 (95% bootstrap CI 0.2088 to 0.3333, two-sided Monte Carlo swap p < 0.00001, zero exceedances in 200,000 draws with plus-one correction). A sensitivity check resampling whole fields gave 0.2143 to 0.3278 with exact field sign-swap p < 0.000001. The target rose 49 times, fell 3 times and stayed in place 39 times. First choices improved from 19 to 62 out of 91, gaining 45 and losing 2.

The plan was saved locally before scoring. We took up to four eligible questions per field with one candidate per negative stratum and one labeled target. We excluded prior CPR samples and reserved IDs, overlapping paper IDs, normalized questions and available abstracts, and checked available titles and abstracts against the 175-project ScholarCatalyst sample. BGE used the ScholarCatalyst query prefix and title plus abstract. Twenty of 455 inputs exceeded its token window. The session model saw only truncated questions and shuffled titles with snippets using the prior instruction. All rankings were saved before scoring. BGE placed the target fourth 17 times, so those cases could never improve and remained in the denominator.

This is a cross-dataset check on fresh examples in a dataset previously used for other experiments. It uses small, constructed pools and single-session judgments. It cannot establish model pretraining independence, official CPR-eval performance, or search quality across a full corpus. The magnitude should not be extrapolated to ScholarCatalyst.

Run `../Puzzle/venv/bin/python cpr_chat_holdout.py prepare` to verify the cached packets, then `../Puzzle/venv/bin/python cpr_chat_holdout.py batch 91` to rescore saved judgments. Files are in `data/CPR/chat_holdout/`.
