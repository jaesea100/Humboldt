# Scientific retrieval comparison

## Blinded ChatGPT official-eval top-10 result

On a frozen, field-balanced subset of 130 official CPR evaluation questions, blinded ChatGPT reranking of BGE's first ten results increased MRR@10 from 0.1485 to 0.2431: +0.0945 (field-clustered 95% CI +0.0489 to +0.1437; exact two-sided field sign-flip p = 0.000397). Hit@1 increased from 14/130 to 28/130, a gain of 10.8 percentage points (95% CI +4.6 to +16.9; p = 0.00439). Targets improved on 21 questions, worsened on 3, and were unchanged on 106.

The sample contains five questions from each of 26 fields. Each question had 31 candidates: one designated target and ten SHA256-selected negatives from each of the three official CPR strata. Every candidate had a verbatim abstract in the released official data. BGE-large-en-v1.5 established the initial order; the session model saw shuffled titles and abstract excerpts for only the top ten, without labels, IDs, fields, BGE scores or ranks. All 130 rankings were committed before the key was opened and the primary analysis ran. Candidate membership was fixed, so Hit@10 remained 39/130; Hit@5 rose from 23/130 to 36/130.

This preregistered result confirms a statistically significant ordering improvement at a larger reranking depth on genuinely held-out CPR evaluation questions. It does not show improved recall beyond BGE's top ten, and absolute recall remains low in the deliberately difficult 31-paper pools. The subset was selected for released-abstract availability, has one designated positive per question while other candidates are unjudged, uses a single chat session, and cannot establish independence from model pretraining.

Frozen artifacts and per-question results are in `data/CPR/official/chat_top10/`. Run `../Puzzle/venv/bin/python -m unittest test_cpr_chat_official.py` to audit selection balance, packet integrity, committed rankings, metric recomputation and invariants.

The primary comparisons use the same questions and candidate papers for each model. The baseline is BGE-large-en-v1.5. SPECTER2 uses the ad hoc adapter for queries, the proximity adapter for papers and Euclidean distance between CLS vectors. Structured reranking uses the baseline order plus MiniLM passage similarity. It extracts problem, method, constraint and outcome sentences. It does not establish that two causal mechanisms match.

## Blinded ChatGPT large-pool result

On all 296 CPR questions searching the shared 1,184-paper pool, blinded ChatGPT reranking of BGE's first three results increased MRR from 0.3691 to 0.4732: +0.1042 (field-clustered 95% CI +0.0813 to +0.1277; exact two-sided field sign-flip p = 0.000000119). Hit@1 increased from 61/296 to 115/296, a gain of 18.2 percentage points (95% CI +14.5 to +22.1). Targets improved on 61 questions, worsened on 4, and were unchanged on 231.

Candidate membership was fixed, so Hit@3 (136/296), Hit@10 (204/296), and Hit@50 (268/296) did not change. This is strong evidence for improved ordering inside BGE's top three, not for improved recall. Packets omitted labels, IDs, BGE scores and ranks; all rankings were committed before scoring. The sample uses CPR training questions and one designated target per question, while other candidates are unjudged.

The same-pool alternatives were lower: structured reranking MRR 0.3628, TF-IDF 0.3011, SPECTER2 0.2628, reciprocal-rank fusion 0.1533, the frozen problem-and-method ranker 0.0760, and its title control 0.0009. Field-clustered comparisons across MRR and Hit@1 remained significant after Holm correction over all 12 exploratory contrasts (adjusted p at most 0.000000358). These comparisons do not remove the benchmark's label and pretraining limitations.

| Sample and primary measure | Alternative | BGE | Alternative score | Difference [95% CI] | Raw p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| CPR hit@10 | SPECTER2 | 68.9% | 52.4% | -16.6 [-22.5, -10.6] | <0.0001 | 0.0001 |
| CPR hit@10 | BGE + structured reranking | 68.9% | 69.6% | +0.7 [-0.7, +2.0] | 0.6250 | 1.0000 |
| ScholarCatalyst MRR | SPECTER2 | 0.5206 | 0.5214 | +0.0008 [-0.0490, +0.0505] | 0.9750 | 1.0000 |
| ScholarCatalyst MRR | BGE + structured reranking | 0.5206 | 0.5084 | -0.0122 [-0.0312, +0.0047] | 0.1983 | 0.5949 |

CPR differences are percentage points. MRR is the mean of the reciprocal of the first relevant rank. Higher values are better. Confidence intervals are pointwise paired bootstrap intervals with 20,000 draws. The CPR analysis resamples fields and uses exact two-sided field swaps. The ScholarCatalyst analysis resamples projects and uses 200,000 random two-sided project swaps with a plus-one correction. Shared authors and candidates can create dependence. Holm correction covers the four primary tests.

## CPR · 296 reused questions

| Method | First | Top 10 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| BGE | 61 | 204 | 0.3691 | 0.3982 |
| SPECTER2 | 36 | 155 | 0.2628 | 0.2805 |
| BGE + structured reranking | 60 | 206 | 0.3628 | 0.3889 |

Each question searched the same 1,184 papers. The designated target is the only known positive for that question. The BGE top 50 contained 268 targets. Reranking moved five into the top 10 and three out. This is an exploratory stress test on reused training questions. No date filter was applied. It is not the official CPR evaluation.

## ScholarCatalyst · 175 reserved projects

| Method | First | Top 10 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| BGE | 63 | 161 | 0.5206 | 0.3588 |
| SPECTER2 | 59 | 165 | 0.5214 | 0.3744 |
| BGE + structured reranking | 58 | 163 | 0.5084 | 0.3546 |

The 32 development projects were excluded. Each question was evaluated only on its supplied pool of author-identified inspirations and topical distractors (7–19 candidates). All candidates fit inside the reranking limit. The model did not receive author rationales. This evaluates ordering within judged pools, not retrieval from the full historical corpus.

## Formal mathematics · statement-only Lean premise retrieval

On 96 previously unused proof states, character TF-IDF searched the full 180,944-declaration statement corpus. Blinded ChatGPT reranking of the top ten improved MRR@10 from 0.0638 to 0.1323 (+0.0685, nominal paired 95% CI +0.0234 to +0.1176, two-sided p = 0.00410). Hit@1 increased from 2/96 to 11/96. Hit@10 was 15/96 for both methods. The complete frozen protocol and scores are in `data/LeanPS/chat_statement_holdout/`.

This formal premise retrieval result uses published positive-only labels and a lexical statement extraction. The source lacks theorem-level clusters, proof origins and import accessibility information. Inference is nominal, and an API model replication and proof-success evaluation remain outstanding. The experiment chiefly identifies full-library recall as the next bottleneck.

## Official CPR · 357 new questions in a shared 4,374-paper pool

The frozen `cpr_scientific_recall.py` comparison included all eligible unused official questions with released target abstracts, excluding prior official query text and target IDs or exact target text in the earlier official sample. All candidates searched one pool of prior cached papers and new targets, excluding the originating paper for each question. The fixed comparison used BGE, word TF-IDF and equal-weight RRF. Prior BGE vectors were reused and new inputs were embedded in content-addressed checkpoints.

| Method | MRR | Hit@10 | Hit@20 | Hit@50 | Hit@100 |
|---|---:|---:|---:|---:|---:|
| BGE | 0.3981 | 205/357 | 225/357 | 272/357 | 303/357 |
| TF-IDF | 0.2843 | 152/357 | 176/357 | 211/357 | 225/357 |
| Equal-weight RRF | 0.3947 | 188/357 | 223/357 | 264/357 | 295/357 |

The prespecified Hit@20 comparison for RRF minus BGE was −0.56 percentage points (whole-field bootstrap 95% CI −4.78 to +3.59, exact two-sided field p = 0.8983, 26 fields). No improvement was detected. BGE remains the scientific candidate-generation default; formal proof-state fusion has independent favorable results on a different task. Recall at broader BGE depths suggests further work on deeper reranking. The scientific pool is constructed from released abstracts with reused distractors and positive-only labels, and is not the full historical literature. The frozen plan, caches and per-query scores are in `data/CPR/official/scientific_recall/`.

## Live API model replication · DeepSeek Pro

An independent provider run used the preserved 130 official CPR blinded top-ten packets and the actual DeepSeek V4 Pro scientific reranker adapter, with the same titles, short excerpts and truncated queries. Candidate labels were independently blinded. The first configuration enabled low-effort thinking with a 2,048-token output allowance. It produced two valid decisions in eight attempts, with six incomplete calls (four explicitly confirmed length stops), so collection stopped without relevance inference. Its attempt ledger is preserved in `data/CPR/official/deepseek_pro_top10/`.

The separate non-thinking configuration froze the complete 130-packet protocol before calls began. It used a 512-token output limit, no tools, and validated the complete permutation. Five of 130 first attempts failed validation; all five succeeded after unchanged-input retries. All 130 questions were retained in the primary analysis. Total estimated peak API cost was $0.1917, conservatively including invalid-call reservations. Across the first valid decisions, latency p50 was 2.02 s, p95 2.89 s, and p99 4.24 s.

| Ranking | MRR@10 | Hit@1 |
|---|---:|---:|
| BGE | 0.1485 | 14/130 |
| DeepSeek Pro, non-thinking | 0.2050 | 22/130 |
| Session ChatGPT (earlier frozen run) | 0.2431 | 28/130 |

The primary DeepSeek minus BGE MRR@10 gain was +0.0565 (+38.0%), with a field-clustered 95% bootstrap CI of +0.0047 to +0.1106 and exact two-sided field p = 0.05048. The primary permutation test was inconclusive at the 5% level. The exploratory DeepSeek minus ChatGPT difference was −0.0381 (exact p = 0.05542). Applying the production API's first-attempt embedding fallback to the five failed requests yields the same aggregate MRR@10 on this sample. These results must not be generalized to other models or reasoning settings. The frozen plan, validated local cache, attempt ledger and rankings are in `data/CPR/official/deepseek_pro_nonthinking_top10/`. Input/output price estimates used the [DeepSeek pricing page](https://api-docs.deepseek.com/quick_start/pricing/) on December 23, 2026.

## Live Supabase abstract-only coverage diagnostic · 120 queries

The production Humboldt extraction gate has 2,059 paper IDs without accepted Pass 1–3 rows or embeddings. All have logged Pass 1 rejection attempts. The 2,035 abstracts meeting the legacy minimum length were embedded locally with the pinned BGE model and stored with text hashes; 47 exceeded the existing 512-token limit, recorded in the stage manifest. Supabase was accessed only for reads. The frozen diagnostic selected eight unused historical cross-domain co-citation query IDs per domain, excluding earlier 200-query fusion tuning and the 60-query pass-enrichment study. It compared the live cross-domain abstract RPC top 100 against the same results merged with local exact cosine scores from all eligible staged abstracts. The comparison retained all 120 queries, including zero-positive results. The original database membership was preserved.

| Method | MRR@100 | Hit@10 | Hit@20 | Hit@50 | Hit@100 | Mean recall@100 |
|---|---:|---:|---:|---:|---:|---:|
| Live BGE | 0.2027 | 51/120 | 60/120 | 74/120 | 82/120 | 40.38% |
| Live BGE plus staged abstract-only papers | 0.2076 | 49/120 | 62/120 | 77/120 | 84/120 | 43.29% |

The primary Hit@20 gain was +1.67 percentage points (domain-clustered 95% bootstrap CI 0.00 to +4.17 points, exact domain p = 0.50). The prespecified comparison is inconclusive. Staged abstracts occupied an average of 3.01 top-20 positions. The increased candidate coverage and descriptive secondary recall improvement warrant further investigation, while the established live retrieval membership remains the default. These historical co-citations serve as positive-only cross-domain relatedness proxies; direct expert transfer judgments remain required. The full plan, source manifest, embeddings and per-query records are in `data/supabase/abstract_coverage/`.

## Pass 1–3 model-input comparison · 60 live cross-domain queries

A complete frozen comparison paired DeepSeek V4 Pro non-thinking reranking with abstract-only versus abstract and Pass 1–3 evidence. All 120 requests have valid rankings across 15 source domains.

| Method | MRR@10 | Hit@1 |
|---|---:|---:|
| BGE | 0.1921 | 6/60 |
| Abstract-only Pro | 0.2121 | 8/60 |
| Pass-enriched Pro | 0.1835 | 6/60 |

The primary enriched-minus-abstract MRR difference was −0.0286 (field-clustered 95% CI −0.0868 to +0.0413, exact two-sided p = 0.4336). The result provides no statistically significant evidence of incremental ranking benefit from the stored passes. Artifacts are in `data/supabase/pass_rerank_cocitation/results.json`.

## Live scientific donor expansion · 800 papers, 80 mathematics/CS citation queries

The frozen acquisition plan selected 80 independent papers each from biology, chemistry, ecology, neuroscience, materials science, geophysics, mechanical engineering, epidemiology, immunology, and physics. All had DOI identifiers and OpenAlex CC BY published-version location metadata. The live Supabase publication verified all 800 original abstract hashes and BGE vectors by read-back. The corpus increased from 13,529 to 14,329 papers and 11,470 to 12,270 searchable abstract vectors. The new papers currently have abstract evidence; their structured passes have explicit missing status.

The frozen evaluation uses 40 source papers that cite at least one selected new donor and 40 old-only controls, balanced across mathematics and CS. A citation is a positive-only proxy for relevant prior work. All 80 source papers and labels were frozen before publication. The primary endpoint is Hit@20.

| Live retrieval | MRR@100 | Hit@10 | Hit@20 | Hit@50 | Hit@100 |
|---|---:|---:|---:|---:|---:|
| Original donor corpus | 0.3080 | 37/80 | 41/80 | 45/80 | 47/80 |
| Expanded donor corpus | 0.4339 | 53/80 | 61/80 | 63/80 | 70/80 |

Hit@20 improved by 25 percentage points (query-bootstrap 95% CI +16.25 to +35.0 points, nominal query-level permutation p ≈ 0.000005). Math improved from 27/40 to 35/40; CS from 14/40 to 26/40. New-citing queries improved from 11/40 to 31/40, while the old-only control remained 30/40; control MRR@100 declined from 0.4474 to 0.4343. The post-publication live top-20 rankings matched the staged ranking sets on every query. Since selection explicitly conditions on citing new papers and citations can overlap across queries, the effect and query-level inference apply to this sample; representative research problems require an independent evaluation. The plan, labels, cached retrieval records, publication receipt and results are in `data/supabase/donor_expansion_v1/`.

## Controlled objective problem solving · 16 frozen tasks

A paired diagnostic uses eight mathematics and eight CS synthetic tasks with independently computed exact numerical or combinatorial references. DeepSeek V4 Pro non-thinking receives the same task without context, with the original live top-three donor abstracts, or with the expanded live top-three donor abstracts. All 48 arms completed under the unchanged protocol, including retries of malformed or incomplete responses (40/48 first-attempt completion; 63 total requests; conservative estimated cost $0.138247). Six of 16 expanded shortlists contained newly added papers (10/48 candidate slots).

| Model context | Correct (all) | Mathematics | CS |
|---|---:|---:|---:|
| No donors | 3/16 | 0/8 | 3/8 |
| Original donors | 2/16 | 0/8 | 2/8 |
| Expanded donors | 3/16 | 0/8 | 3/8 |

The primary expanded-minus-no-context gain was zero (paired 95% CI −18.75 to +18.75 percentage points; p = 1.0). Expanded minus original was +6.25 points (CI −12.5 to +25 points; p = 1.0). This small diagnostic found no evidence of improved objective problem-solving performance, with poor raw solver accuracy in all three arms. It measures synthetic tasks using abstract-only context, lacks expert transfer judgments, and does not establish frontier problem-solving utility. Artifacts are in `data/supabase/donor_expansion_v1/problem_solving/`.

### Exploratory reasoning-enabled follow-up (incomplete)

A separate frozen follow-up retained all sixteen tasks and compared the same DeepSeek Pro model with low reasoning enabled and a 4,096-token allowance, with and without expanded donor context. Twenty-nine of 32 responses completed after 36 requests, estimated peak cost $0.336148. Every valid response was correct: 14/14 baseline and 15/15 with expanded donors. Two baseline and one expanded responses remained incomplete after two attempts each. Spending stopped in response to the request to minimize provider credits. Over the sixteen tasks the unknown complete correct-count difference is bounded by −1 to +2. No full paired statistical inference is available, and the valid-response ceiling makes this diagnostic insufficient to assess frontier usefulness. The original results remain intact. See `data/supabase/donor_expansion_v1/problem_solving/reasoning_followup/interim_summary.json` and its frozen plan and ledger.

## Hard construction pilot · eight certificate-checked math/CS subproblems

Eight feasible combinatorial constructions were frozen with locally checked witnesses: cyclic difference sets, Golomb rulers, linear codes, sum-free colorings, sorting networks, shortest common supersequences, synchronizing automata, and graph bandwidth. The paired baseline and Humboldt arms used DeepSeek V4 Pro with low reasoning and a 4,096-token limit. Humboldt supplied two live Supabase donor abstracts and two math/CS technical passages, each clipped to 600 characters, through the authenticated combined embedding API. No paid reranking or explanation calls were made. Both arms used the same validation checks and max one retry for malformed or incomplete responses. The total peak-price estimate was $0.347542 (25 requests; $0.36 cap).

| Model context | Solved | Valid certificate-format responses | Mathematics solved | CS solved |
|---|---:|---:|---:|---:|
| No research context | 5/8 | 5/8 | 2/4 | 3/4 |
| Humboldt | 3/8 | 3/8 | 2/4 | 1/4 |

All eight completed responses were correct. Incomplete model responses were counted as unsolved under the frozen operational endpoint. The paired gain was −25 percentage points, exploratory bootstrap CI −62.5 to 0 points and permutation p=0.5014. The two arm-specific differences are CS tasks that completed in the no-context arm and remained incomplete with retrieval. The corpus returned weakly related research for several tasks. This small pilot provides no evidence of a solving benefit; it is limited by model reasoning budgets, candidate relevance and lack of independent frontier benchmarks. Frozen packets, independent witnesses, exact retrieved context, ledger and results are in `data/supabase/hard_research_v1/`.

## Selective solver context · eight fresh certificate tasks

The original hard pilot retrieved two donors and two passages for every problem, even when the references were weak. All recorded incomplete Pro responses ended at the configured token limit. We expanded the technical index with 701 OpenAlex abstracts carrying CC BY published-version license metadata, preserved all 3,502 existing passage vectors, and verified all 4,216 resulting passage offsets and encoder limits. An opt-in solver-context mode combines dense and lexical candidate retrieval, requires matching technical phrases, returns at most two distinct source excerpts of up to 480 characters each, and can return no context.

On eight freshly authored math/CS construction tasks with local certificate checks, DeepSeek Flash with reasoning solved **7/8** with and without selective context. It solved all four tasks that received different context in both conditions. Four abstentions replayed the identical baseline request; one of these tasks failed to complete in the baseline. The fixed pilot used 12 unique requests and an estimated $0.019804 at peak prices. It shows equal performance on this sample, with substantial ceiling and coverage limits. The model and tasks differ from the earlier Pro pilot. Artifacts are in `data/supabase/solver_context_holdout_v2/`.

The targeted Pro replay used the two original regression tasks, sorting networks and synchronizing automata. The original no-context certificates remained valid. With the expanded index and shorter selected excerpts, both context prompts again hit the same 4,096-token limit, at an estimated combined cost of $0.033483. Selective retrieval did not resolve these completion failures. The targeted replay is exploratory and does not estimate generalization. See `data/math/technical_focused_v2/rescue_diagnostic.json`.

## Larger hard holdout · matched retries after baseline failure

The frozen screen contains 24 certificate tasks across six families: Golomb rulers, generalized Schur colorings, binary linear codes, reset words, graph bandwidth, and shortest common supersequences. There are four instances per family. Local checks established feasibility and scored every returned certificate. For each family, one topic-relevant, licensed abstract was curated from the verified Humboldt index before scoring. This tests the incremental value of curated indexed evidence, with automatic retrieval outside the comparison.

DeepSeek Flash with a 3,072-token limit solved 5/24 on the first no-context pass. The frozen selection rule chose two failures per family for a fresh matched retry with and without evidence. Each arm solved **1/12**, the same code instance. In both arms, 11/12 responses ended at the token limit. Thus the experiment observed zero gains and zero losses, with little ability to distinguish the value of the references when the solver rarely produces a completed answer. The 48 total requests cost an estimated $0.171503 at peak prices, under the $0.205 cap. Several instances share construction families and the sources are abstracts, so the result does not generalize to other solver budgets, full methods, or open research problems. Frozen tasks, evidence, witnesses, ledger and scores are in `data/supabase/larger_solver_holdout_v1/`.

## Higher-budget actionable-evidence pilot · four prior failures

Four prior paired failures were frozen for a fresh comparison: a Golomb ruler, generalized Schur coloring, an automaton reset word, and graph bandwidth. Both arms used DeepSeek Flash with a 12,288-token limit, four times the previous holdout cap. The treatment included one exact indexed Humboldt abstract and a separately labeled analyst adaptation that translated the source method into steps without providing a worked answer. The control received only the task. One request per condition and no paid retries were allowed.

Both arms solved the same **2/4** tasks (Golomb ruler and graph bandwidth). Both hit the token limit on the Schur coloring and reset word. Eight calls cost an estimated $0.095813 at peak prices against a $0.125 cap. This small reused-instance diagnostic found no incremental solving gain from the packaged evidence. It does not isolate the source excerpt from its analyst adaptation or test automatic context selection. See `data/supabase/actionable_solver_pilot_v1/` for exact inputs and results.

## Local-tool paired pilots · eight previously screened failures

Two fixed four-task comparisons used DeepSeek Flash in non-thinking mode with the same bounded local certificate search and exact verification tools, including a 4,096-node allowance per search, at most three tool calls per arm, and up to four provider turns per arm. The treatment received the indexed excerpt and labeled analyst adaptation from the actionable-evidence pilot. The control received the same task and tools. The second group used separate previously failed instances from the same four families. The tools search only task constraints and do not read the answer key or run model code.

| Sample | Tools only | Tools and Humboldt |
|---|---:|---:|
| First set | 2/4 | 3/4 |
| Second set | 3/4 | 4/4 |
| Combined | 5/8 | 7/8 |

On the discordant ruler task, only the Humboldt arm obtained a valid search certificate. On the discordant coloring task, both obtained a valid certificate but only the Humboldt arm submitted it in parseable final JSON. Valid certificates obtained during tool use were 6/8 for control and 7/8 for Humboldt. Both conditions solved all reset and bandwidth tasks. Two treatment-only wins and zero control-only wins yield a nominal two-sided exact paired p = 0.50, with family and instance dependencies limiting inference. The experiments do not isolate the excerpt from the analyst adaptation. Prior no-tool runs used different inference settings. Total estimated cost was $0.010029 over 50 provider calls. See `data/supabase/tool_solver_pilot_v1/` and `data/supabase/tool_solver_replication_v1/` for frozen plans and traces.

## Verified tool fallback · authenticated API rerun

The experimental solver endpoint revalidates a local tool certificate before returning it when no valid final model answer is available. It labels the source as `verified_tool_fallback`, reuses completed responses within the server session, and does not call the model to format a fallback. Free replay recovered one baseline result, changing the earlier combined comparison from 5/8 vs 7/8 to 6/8 vs 7/8. The fresh authenticated API rerun on the same eight frozen tasks returned 7/8 with tools alone and 6/8 with tools plus Humboldt. Two malformed final responses were recovered by the fallback, one in each arm. Fifty provider calls cost an estimated $0.007400. The small repeated-task comparisons provide no reliable solving advantage from additional Humboldt context.

## Fresh holdout · hard tasks screened against the bounded local tools

The holdout froze 16 feasible instances, balanced across math and CS with four each of Golomb rulers, Schur colorings, reset words, and graph bandwidth. Every instance exhausted the unchanged default 4,096-node search from an empty prefix before paid scoring. An offline audit found that 15/16 reached the budget for all three available branching orders. A separate free diagnostic using 16,384 nodes and the default order still exhausted its budget on all 16. This is a deliberately difficult slice of four related synthetic families; Schur intervals are nested and ruler constructions can be related.

Both arms used the authenticated verified solver API, identical Flash non-thinking settings, tool limits, and certificate fallback. The treatment received the frozen family-level indexed excerpt and analyst adaptation. Tools alone and tools plus Humboldt each solved **1/16**, the same bandwidth instance. The latter final response was malformed, and the API recovered the tool certificate after independently checking it. The other 15 pairs produced no valid certificate in either condition. Searches hit the node cap 45 times without context and 41 times with context. The comparison shows no observed solving gain under this search budget and has a strong floor effect. Estimated peak-price cost was **$0.022332** across 104 provider requests, under the $0.065 cap. See `data/supabase/fresh_tool_holdout_v1/` for the screen, witnesses, frozen API plan, results and traces.

## Upgraded local search · same 16-task holdout

The upgraded tools use OR-Tools CP-SAT constraint propagation for ruler, coloring, and bandwidth tasks, and bit-mask breadth-first search for reset words. The local preflight started with an empty prefix and found independently verified certificates for 12/16, versus 0/16 with the original default search. All four rulers exhausted the upgraded default search and remained candidates for model-guided prefixes. CP-SAT used one worker with a deterministic-time cap of 3 and a wall cap of 12 seconds. The subset search was bounded to 65,536 states. The same tools, limits, model, certificate checker and verified fallback were available to both arms.

The verified API rerun returned **14/16 in each arm**, compared with 1/16 in each arm with the prior tools. Both conditions solved the same 14 and left the two 12-mark rulers unsolved. The improvement came from the upgraded search package, including its tool description and search limits; the experiment does not isolate individual changes. There was no observed incremental gain from the curated Humboldt context. The rerun used 99 DeepSeek calls at an estimated peak cost of $0.018914. The 16 task inputs and source notes match the original frozen holdout. See `data/supabase/fresh_tool_holdout_upgraded_v2/` for the preflight audit, plan, and results.

## Anchored ruler search, fresh hard holdout, and local solver API

A native anchored search tracks used differences as bit sets, starts with required marks, and eliminates incompatible future candidates. It independently solved the two remaining 12-mark rulers from the prior holdout in 3,563 and 11,877 search nodes. The certificates were independently validated without reading the saved witnesses or calling a model. The authenticated local pilot endpoint subsequently solved all **16/16** original problems with verified certificates and zero model calls. The original tool-enabled comparison returned 1/16 per arm; the first solver upgrade returned 14/16 per arm.

A distinct eight-task holdout (four larger anchored rulers and four newly generated reset automata) was frozen after the expanded default tools exhausted their budgets locally. Ruler feasibility used independently verified published mark gaps. Both same-tool Flash arms solved **0/8**, with and without a Humboldt excerpt and method adaptation. Fifty-five calls cost an estimated **$0.011615**. This is a floor-limited result for two construction families. [Source for the published ruler gaps](https://bth.diva-portal.org/smash/get/diva2%3A836625/FULLTEXT01.pdf#page=118).

In a post-holdout engineering check, the local solver applied reverse search over state pairs and used their merge words to shrink the full active state set. It solved all four fresh automata without paid calls. Those cases were already seen at this stage, so this verifies the implementation and does not establish generalization. The larger ruler cases still need stronger search. Artifacts are in `data/supabase/fresh_tool_holdout_upgraded_v2/` and `data/supabase/hard_upgraded_holdout_v1/`.

A separate zero-credit replication retained all 16 newly generated automata on 18–22 states. It applied the same 64-symbol target and checked each certificate. Bounded subset BFS solved 0/16; pair merging followed by subset BFS solved **16/16**. This independently confirms the algorithmic improvement for this synthetic automaton family. Pair merging finds a feasible reset word under the bound and makes no claim of finding the shortest word. See `data/supabase/pair_merge_replication_v1/`.

## Verified optimization API · assignment and flow

The authenticated local API added rectangular minimum-cost assignment and directed maximum flow. The assignment certificate checks distinct columns, dual feasibility and objective equality. The flow certificate checks edge capacities, conservation and equality with a separating cut. On 64 seeded cases, all 32 assignment optima matched SciPy and all 32 flow optima matched NetworkX. These checks included negative costs, ties, disconnected graphs and parallel arcs. The API used zero model calls.

A fixed subset of eight assignment and eight flow cases was sent to DeepSeek Flash in non-thinking mode without tools, asking for the exact scalar optimum. All 16 responses completed, with **1/16** correct versus **16/16** for the local API. Estimated peak model cost was $0.003959. This comparison tests structured algorithm instances against an unaided model, with no inference about code generation or scientific context. See `data/supabase/combinatorial_api_v1/` and `data/supabase/combinatorial_model_v1/`.

## Standalone Python implementation checks

The authenticated Python downloads ran in an isolated standard-library interpreter on 80 new seeded instances, matching all independent assignment and flow optima. A separate stdin/stdout compatibility test passed both published examples and 14 additional generated cases, up to 200 assignment rows and 500 flow vertices. Assignment output was also checked as a valid one-to-one mapping. The tests ran locally without submissions to the external judge or model calls. Artifacts are in `data/supabase/solver_exports_v1/` and `data/supabase/contest_solver_v1/`. [Task Assignment](https://cses.fi/problemset/task/2129) and [Download Speed](https://cses.fi/problemset/task/1694).

## Anchored ruler search with minimum-span bounds

The local API now reserves mandatory distances and uses proven lower bounds on the length of every contiguous subruler. When the requested bound is the known minimum, the search tries both orientations under a shared node limit. It found verified solutions for the previously unresolved 15- and 16-mark problems in 13,310,234 and 28,222,330 nodes. The 17- and 18-mark problems still ended at the search budget. A separate eight-case diagnostic used new anchor combinations on two known 13- and 14-mark constructions, including two relaxed length limits. All eight passed the live API checker. The ten successful cases used no model calls. See `data/supabase/ruler_span_v1/`. [Published ruler lengths and gaps](https://bth.diva-portal.org/smash/get/diva2%3A836625/FULLTEXT01.pdf#page=118).

## Prose-to-solver routing

On 18 newly authored problems across six supported families, Flash translated all 18 into the expected structured inputs. The authenticated API returned 16 verified solutions, compared with four correct direct Flash answers. Both arms used non-thinking Flash. The estimated combined cost was $0.007504. The two remaining automata were unsynchronizable. After adding a closed-pair obstruction checker, the local replay returned two independently verified impossibility certificates at zero additional model cost. The original score remains 16/18. These generated statements are clearly specified and the study measures the integrated solver, with no retrieval comparison. See `data/supabase/problem_router_v1/`.

## Constrained assignments and translation fidelity

On 12 fixed prose problems involving forbidden worker-job pairs, the previous router returned seven incorrect interpretations and rejected five. Sparse assignment support raised the score from 0/12 to 9/12. A deterministic reconciliation pass preserved explicit numeric matrices and forbidden pairs, correcting three cached translations without another provider call. A new 12-case sample with different data, wording and mixed index conventions scored 12/12, with five corrected model translations. The local optimizer independently matched SciPy on 256 generated sparse matrices, including 45 infeasible instances. The verifier checks the exact neighbor set of a deficient row subset for infeasibility, or primal and dual equality for a solution. See `data/supabase/sparse_assignment_v1/`. These tests cover explicit numeric lists; arbitrary prose still requires interpretation review.

## Formal verification of impossibility certificates

Lean 4.19.0 checked 89 saved instance proofs, including 41 reset automata and 48 assignment cases. The reset theorem excludes every finite input word by induction on the closure of distinct state pairs. The assignment theorem excludes every injective assignment by comparing the number of affected rows with their available columns. Both use the original transition tables or allowed cells, with the random matrices reconstructed from the frozen seed. The checks use standard Lean axioms and no admitted proofs. These are applications of known arguments, with no novelty or uniqueness claim. A budget stop or incomplete search remains a separate status.

The live playground can request a standalone checked Lean proof for these two kinds of infeasibility. The probe checked both exports independently and confirmed that a bounded search failure did not return a proof. See `proofs/verify.py`, `proofs/Obstructions.lean` and the two example proof files.

## Reproduction

The protocol and code fingerprints are in `data/scientific/protocol.json`. Run `scientific_embed.py` with arguments `cpr specter`, `scholar specter` in Mercury’s Python environment and `scholar bge` in Puzzle’s. CPR BGE uses the earlier replication cache. Use Mercury for `verify_scientific.py`. Use Puzzle for `scientific_benchmark.py` with `cpr`, `scholar`, then `report`. Existing result files are protected. Run `scientific_report.py` to regenerate this summary from saved results.

Input datasets are [CPR](https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset) and [ScholarCatalyst](https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst). ScholarCatalyst is licensed CC BY-NC 4.0.
