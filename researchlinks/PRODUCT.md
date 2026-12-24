# Research Links product direction

## Mission

Research Links is research-discovery infrastructure for AI labs and frontier researchers. Given a research problem, conjecture, failed approach or technical constraint, the API should surface technically applicable ideas that would be difficult to find through terminology or topical similarity alone.

The product is not a claim that an automatically suggested connection is correct. It returns ranked leads, supporting passages, provenance and uncertainty so that a research system or expert can inspect and test them.

## Product contract

The core pipeline is intentionally separated into stages:

1. Candidate generation retrieves a high-recall set from a versioned corpus.
2. Transferability reranking orders a bounded candidate set using the stated problem and candidate evidence.
3. Evidence assembly identifies the passages and technical objects supporting each proposed connection.
4. The API returns both retrieval and reranking provenance. It never presents a model judgment as a verified scientific fact.

Every response should ultimately make these facts recoverable:

- corpus and document versions;
- embedding model and index revision;
- initial retrieval rank and score;
- reranking model, prompt version, candidate depth and cache status;
- final rank and any calibrated or explicitly uncalibrated scores;
- source passages used to support the connection;
- known truncation, missing-text and provider-fallback conditions.

## Current validated claim

On a frozen, field-balanced subset of 130 official CPR evaluation questions, blinded ChatGPT reranking of BGE's top ten improved MRR@10 from 0.1485 to 0.2431. The field-clustered difference was +0.0945 (95% CI +0.0489 to +0.1437; exact p = 0.000397). This supports second-stage ordering. It does not establish recall beyond BGE's candidates, correctness of generated explanations, or performance on frontier mathematics.

## API evolution

The first API increment keeps the existing routes compatible and adds opt-in `ranking: "llm"`. Results retain `retrieval_score`, `retrieval_rank` and `final_rank`. The response-level `ranking` object reports whether reranking was requested and applied, provider provenance, candidate depth, cache use, or an explicit embedding fallback.

The versioned API now includes a synchronous vertical slice and a durable single-host job path:

- `POST /v1/discover` executes a bounded request synchronously;
- `POST /v1/discoveries` accepts a structured research problem and enqueues it;
- `GET /v1/discoveries/{id}` returns job state and reproducible results;
- `GET /v1/documents/{id}` exposes document and corpus provenance;
- `POST /v1/feedback` records expert judgments without treating them as ground truth;
- `GET /v1/models` reports available retrieval and reranking configurations.

The current durable queue uses transactional SQLite leases and a separate worker. It is an intentionally limited single-host implementation. Multi-region production still requires an external database/queue, encrypted storage, retention automation, revocable customer identities, quotas and observability.

## Mathematics and AI research

Abstract-level papers are insufficient for mathematical discovery. The mathematical corpus should preserve section structure and index definitions, theorems, lemmas, proof steps, counterexamples, reductions, assumptions and computational techniques. Retrieval units must link back to stable source locations and surrounding context.

The full-text implementation ingests licensed LaTeX into versioned sections, definitions, theorems, lemmas, propositions, corollaries, proofs, examples, counterexamples, assumptions and remarks. It constructs token-bounded passages with exact source offsets and serves them through `/v1/math/discover`. Four real CC BY papers form the current 360-passage pilot. Its source-derived development diagnostic supports structural filtering, pending independent transfer evaluation.

Evaluation must measure technical usefulness rather than topical resemblance. Suitable test families include historical proof dependencies, rediscovery of known cross-field transfers, expert-authored hard negatives, blinded researcher judgments and prospective studies measuring whether a lead advances an active problem. Benchmark construction must remain separate from product telemetry.

The first independent formal proof-state diagnostic uses 64 queries from a pinned LeanDojo-derived public benchmark and a shared pool of 2,166 declarations. Character n-gram TF-IDF achieved MRR 0.4643 versus BGE 0.3465. A later exploratory equal-weight reciprocal-rank fusion achieved 0.4364. This suggests an explicit lexical candidate-generation path for formal notation, subject to independent validation. Details and limitations are in `data/LeanPS/README.md`.

A disjoint 128-query replication with 8,443 candidates achieved TF-IDF MRR 0.3455 versus 0.2178 for BGE (paired difference +0.1276, nominal query-bootstrap interval +0.0688 to +0.1885). Fixed fusion achieved 0.2988. The product now provides an opt-in `/v1/lean/discover` route for formal proof states using a versioned lexical index and optional LLM reranking. This is premise retrieval from a pinned published corpus, distinct from evidence of proof success or novel scientific transfer.

A later blinded evaluation on 96 disjoint proof states searched the full 180,944-declaration statement-only corpus and reranked the first ten results. ChatGPT improved MRR@10 from 0.0638 to 0.1323 (nominal paired 95% CI for the gain +0.0234 to +0.1176, p = 0.00410) and Hit@1 from 2/96 to 11/96. Only 15/96 queries had any labeled premise in the shortlist. The next quality priority is full-library candidate recall. The API supports an independently configured Lean-specific reranking model and reports its model and prompt provenance. Live provider replication and theorem-level evaluation remain outstanding.

A subsequent full-library recall comparison on 128 new proof states found that three-list lexical fusion raised statement-only Hit@20 from 45/128 to 56/128, and MRR@100 from 0.1208 to 0.1660. The primary Hit@20 gain was inconclusive after adjustment for three planned comparisons (Holm p = 0.0575). Fusion is a candidate for independent replication before changing the production retrieval configuration.

The prespecified 256-query replication independently confirmed the three-list statement-fusion recall gain. Hit@20 increased from 34.77% to 43.75% (+8.98 percentage points; nominal paired 95% CI +4.30 to +13.67, p = 0.000430) and Hit@100 from 53.13% to 62.50%. The service now exposes the method as `statement_fusion`, preserving provenance and the established retrieval defaults.

The real authenticated local HTTP service has also passed 1,024 mixed paper, passage and Lean discovery requests at 16 concurrent clients with zero errors or result-order mismatches. Throughput was 47.68 requests/s and p95 latency 683 ms on the current frozen local corpus. A sparse-column layout accelerated the Lean lexical stage; 192 operational parity queries had identical top-1,000 rankings. The measured service has no live reranking provider or external vector database. See `data/operations/README.md` for workload details and limitations.

Scientific retrieval was independently stress-tested on 357 unused official CPR questions searching a shared 4,374-paper pool. BGE Hit@20 was 63.03%, versus 62.46% for equal-weight BGE/TF-IDF fusion (field-clustered p = 0.8983). BGE Hit@50 and Hit@100 were 76.19% and 84.87%, respectively. The scientific retrieval default therefore remains BGE, with wider reranking depths and larger natural-language corpora as next quality targets. See `SCIENTIFIC_RESULTS.md` for the protocol and limitations.

Live Qdrant 1.21.0 on the 11,434-paper scientific snapshot achieved 100% unrestricted and 98.67% cross-field Recall@20 against exact NumPy, with 100% top-one agreement on 128 seeded queries. The authenticated API passed 256 concurrent HTTP paper requests through the real vector backend with zero errors or rank-order instability, 23.59 requests/s, and p95 latency of 817 ms. These local operational results do not measure scientific relevance or managed deployment reliability. See `data/operations/README.md`.

The configured live DeepSeek Pro API adapter was exercised end to end with the real BGE index, returning provider provenance and a cache replay. In a separate completed 130-question official CPR replication, the non-thinking model achieved MRR@10 0.2050 versus 0.1485 for BGE (field-clustered exact p = 0.05048), so provider-specific relevance remains inconclusive at the 5% threshold. The earlier session ChatGPT result was 0.2431. First-attempt validation succeeded on 125/130 packets; unchanged-input retries yielded 130/130. Estimated peak cost was $0.1917; p95 valid-call latency was 2.89 s. The low-thinking configuration had six incomplete calls in eight attempts and no complete relevance estimate. DeepSeek remains an explicitly configured option, with production default retrieval still independent of provider selection.

The new scientific API now supports the existing Humboldt Supabase schema directly. The read-only live integration test returned ten unrestricted and ten cross-field papers with all three stored extraction passes, exact abstract hashes, document lookup and source-paper related retrieval. DeepSeek Pro then successfully reranked the live ten-candidate shortlist and replayed the cached ordering. Supabase remains the central scientific source of truth, with live vector retrieval and stored Pass 1–3 records separately identified. The actual stored embedding revision is missing from the legacy database, and the existing abstract RPC requires client-side adaptive overfetch and ordered pagination for filters; provenance explicitly identifies both limitations. See `data/operations/supabase_live_v1.json`.

The product now includes an opt-in scientific candidate depth of up to fifty using a bounded multi-stage model ranking. The default remains ten until independent relevance validation shows a benefit. Tests exercise full-candidate coverage, atomic fallback, stage and usage provenance, and cache replay.

The existing corpus membership audit found 2,059 papers with recorded Pass 1 rejections and no accepted extraction stages or abstract vectors, of which 2,035 meet the legacy 100-character abstract minimum. This is an extraction-gated coverage gap, with a substantial share of historical rejection attempts marked procedural/no-outcome or background. The local-only coverage study stages these abstracts while preserving rejection history and the existing database. Puzzle's `embed_p2.py` now checks for a non-null canonical vector and fills only missing canonical values, allowing an abstract-only donor row to be indexed before accepted P2 backfill.

The frozen 60-query pass-enrichment comparison completed all 120 model rankings. Abstract-only DeepSeek Pro achieved MRR@10 0.2121, Pass 1–3-enriched Pro 0.1835, and BGE 0.1921. The primary enriched-minus-abstract difference was −0.0286 (field-clustered 95% CI −0.0868 to +0.0413; p = 0.4336). Abstract-only ranking remains the current configuration; the passages and structured passes remain available for evidence. Provider rejection triggers explicit embedding fallback or explanation unavailability, with per-process cooldown for account and rate-limit failures. Stored Pass 1 evidence can already be returned with exact abstract-bound quote offsets independently of any live model call.

The completed abstract-only coverage diagnostic compared the live corpus against a merge with all 2,035 locally staged eligible rejected abstracts on 120 frozen historical co-citation queries. Hit@20 rose from 60/120 to 62/120 (+1.67 percentage points, domain-clustered exact p = 0.50); descriptive Recall@100 increased from 40.38% to 43.29%. The primary result is inconclusive. Staged vectors and provenance remain available for future independent testing without changing the live corpus. The optional filtered Supabase RPC migration is prepared for deployment and verification, while the current live adapter supports bounded ordered pagination and safe retries.

The research product now targets mathematics and computer science through `POST /v1/research/discover`, using one query embedding for the live Supabase donor corpus and licensed technical passages. The verified full-text corpus has 27 documents, 1,128 structural units, and 3,502 passages (3,125 math/CS passages). All 112 frozen integration requests succeeded with source-grounded provenance and full Pass 1–3 coverage on 2,240 donor instances. Source-derived technical document retrieval hit 12/12 at top ten, and a separate ten-query structural unit diagnostic hit 10/10 with structural filtering versus 7/10 over all passages. Of 100 official CPR mathematics/CS questions, only one target DOI was eligible in the live donor corpus; it appeared in the top twenty. This limited donor coverage is the primary independent relevance-validation gap. The live provider returned HTTP 402; both ranking stages explicitly degraded to embedding order. See `data/math/arxiv/frontier_v1/README.md` and `data/supabase/frontier_validation_v1/results.json`.

The live Supabase donor corpus now contains 14,329 papers and 12,270 abstract vectors following an independently selected, CC BY-metadata expansion of 800 papers across ten scientific fields. Verified live Hit@20 increased from 41/80 to 61/80 on a frozen mathematics/CS historical citation benchmark conditioned on new-donor citations and old-only controls. The old-only control remained 30/40, while MRR declined slightly. New donor records report missing Pass 1–3 evidence explicitly. The authenticated combined research API was independently verified returning new donors with exact source hashes and license metadata. A live DeepSeek Pro smoke succeeded on both donor and technical passage reranking, and the evidence explanation returned HTTP 200 with four exact source quotations. See `data/supabase/donor_expansion_v1/` and `data/operations/frontier_provider_smoke_v2.json`.

The frozen 16-task math/CS objective solving diagnostic found 3/16 correct with no context, 2/16 with original donors, and 3/16 with expanded donors (paired primary p = 1.0). The retrieval coverage gain has yet to translate into demonstrated solving improvement. The low non-thinking solver accuracy and abstract-only context constrain interpretation. Actual research-lab utility and frontier task performance remain open validation milestones.

A separate exploratory reasoning-enabled diagnostic completed 29/32 responses, all correct, with two no-context responses and one expanded-context response incomplete. Remaining attempts were paused for provider cost control. The response ceiling makes harder independently selected math/CS research benchmarks essential for measuring incremental solving value. All experiments and provider calls have persisted results and ledgers for cost-efficient resumption.

## Delivery phases

### 1. Reliable vertical slice

- provider-neutral reranking contract and deterministic cache;
- one production model adapter with timeouts, retries and spending limits;
- versioned discovery schema and explicit degradation behavior;
- authentication, quotas, structured logs and request tracing;
- reproducible end-to-end tests against a fixed corpus snapshot.

### 2. Retrieval quality

- replace full-matrix local ranking with a durable vector index (a revision-validated Qdrant backend and idempotent publisher now exist; local parity and HTTP load tests have passed, managed deployment and sustained larger-corpus validation remain);
- hybrid dense, lexical and citation candidate generation;
- corpus ingestion, deduplication, licensing and versioning;
- larger candidate pools and multi-stage reranking;
- recall-oriented evaluation independent of reranking.

### 3. Evidence-backed transfer

- passage-level evidence retrieval;
- structured connection hypotheses separating source mechanism, target constraint and proposed transfer;
- contradiction, missing-assumption and unsupported-claim checks;
- confidence language grounded in measured calibration rather than raw model scores.

### 4. Frontier mathematics

- structured arXiv and open-access mathematical text ingestion;
- theorem-, definition- and proof-level retrieval;
- integrations for research agents and theorem-proving systems;
- expert partnerships and prospective evaluation on real open problems.

## Non-negotiable principles

- Preserve negative results and frozen evaluations.
- Do not optimize on the held-out test set after it is opened.
- Keep retrieval, reranking and explanation quality as separate measured claims.
- Cache by complete input and model provenance, never by query text alone.
- Make fallbacks and partial failures visible to clients.
- Do not expose private research queries to a provider without an explicit deployment policy.
- Prefer reproducible evidence over persuasive explanations.
