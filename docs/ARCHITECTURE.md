# Puzzle — Architecture

How Puzzle works, end to end. Current as of 2026-06-08.

> **Cleanup note (2026-08-23).** The causal retrieval leg and the SPECTER2
> columns described below are **gone** — see §3 and §4. `embeddings` now holds
> three vectors per paper, all bge-large 1024-dim.

> **Snapshot note (added 2026-08-22).** The per-family paper counts in §2 and the
> "8 domains" figure are a 2026-06-08 snapshot of a 5,686-paper corpus. The corpus
> later grew to roughly 13,500 papers across 15 fields. The *structure* described
> here — the ten families, the embedding spaces, the fusion logic, the flags — is
> current; the *counts* are not. §4's caution that the fusion weights are untuned
> was subsequently confirmed by measurement: see `docs/research/RESULTS_fusion_weights_cocitation_2026-07-30.md`.
 Front door: the repository `README.md`. To run things: `OPERATIONS.md` (same directory).

---

## 1. Pipeline

```
OpenAlex API → ingest.py → pass1.py → pass2.py → pass3.py → embed_p2.py + embed_p3.py → server.py → frontend.html
```

| Stage | File | What it produces | Table |
|---|---|---|---|
| Ingest | `ingest.py` | Concept-ID pull from OpenAlex + keyword/LLM relevance filters; dedup; per-domain configs | `papers` |
| Pass 1 | `pass1.py` | Faithful causal extraction (DeepSeek, temp 0.0) — what causes what | `pass_1` |
| Pass 2 | `pass2.py` | Ontology labels (mechanism_types, system_type, effect_type) + a deterministic `canonical_sentence` | `pass_2` |
| Pass 3 | `pass3.py` | Mechanism **family** + `structural_principle` + `system_dynamics`, then a deterministic `PHRASE_MAP` lookup → a domain-neutral canonical phrase | `pass_3` |
| Embed | `embed_p2.py`, `embed_p3.py`, `embed_abstract.py` | 1024-dim vectors (`BAAI/bge-large-en-v1.5`) | `embeddings` |
| Serve | `server.py` | FastAPI `/query` retrieval | — |

`pass3_rephrase.py` is a **tool** (not in the main pipeline): it re-derives P3 for specific paper IDs (`--rephrase-ids …`) and imports `pass3.py` as its base.

## 2. The 10 mechanism families (with corpus depth)

| Family | Papers | Domains | Notes |
|---|---|---|---|
| threshold_driven_failure | 1,724 | 8 | deepest; "gradual stress → sudden failure" |
| cascading_amplification | 973 | 8 | "small change snowballs" |
| energy_dissipation_under_constraint | 819 | 8 | "absorb energy without failing" |
| resource_constrained_optimization | 739 | 8 | "allocation under limits" |
| adaptive_structural_response | 564 | 8 | learning / plasticity / remodeling |
| feedback_controlled_stability | 401 | 8 | closed-loop return to setpoint |
| network_propagation | 252 | 8 | spread via topology |
| diffusion_mediated_transport | 120 | 8 | spread along a gradient |
| hierarchical_load_distribution | **54** | **3** | thinnest — the H7 gap |
| oscillatory_equilibrium | 40 | 7 | thin |

Thin families (hierarchical, oscillatory, diffusion, network) are the demo soft spots.

## 3. Embeddings (the `embeddings` table)

Three vectors per paper, all `BAAI/bge-large-en-v1.5` at **1024 dimensions**:
- `vector_canonical` (**P2**) — embedding of the P2 canonical sentence. Carries topical/domain signal (clusters by field).
- `vector_p3` (**P3**) — embedding of the P3 canonical phrase. Domain-neutral; this was meant to be the cross-domain signal. Flagged stale since 2026-07-29 — the vectors were built from the pre-backfill text and need recomputing.
- `vector_abstract` — embedding of the raw abstract. The strongest single space on the co-citation benchmark, and **since 2026-08-23 the only leg with ranking weight**. Fully populated: 11,470 of 11,470. It sat at 9,684 until the backfill; the missing 1,786 would have ranked on a floor score once this leg started carrying the ranking.

**Removed 2026-08-23** (migration 016): `vector_causal_summary` (weight 0 by
default; the `causal_max` config measured recall@100 0.1134 against a 0.1194
baseline), `vector_mechanism_types` and `vector_constraints` (never read), and
the three `*_specter2` columns (zero rows ever populated — that migration was
specified in 006/007 and never run). The SPECTER2 migration is **not** pending;
it is abandoned. Dropping these took the database from 1,192 MB to 465 MB.

`embed_p2.py` builds P2 (+ causal); `embed_p3.py --null-only` builds P3 (paginated).

## 4. Retrieval (`server.py` `/query`)

Flow per query:
1. Embed the query (raw, or DeepSeek-rewritten if `rewrite=true`).
2. **Query-side normalization (qnorm, default ON):** classify the query into one of the 10 families → map to a curated domain-neutral phrase → blend its vector with the raw query vector for the **P3 leg only** (`p3 = (1-b)·raw + b·phrase`, `b=0.7`). P2 and causal keep the raw query. Fixes the "documents are classified but the query was matched raw" asymmetry that misrouted A2/E3/G2.
3. Vector search each space (top-`fetch_limit`, HNSW `ef_search=200` baked DB-side).
4. **Fuse:** `score = Σ wᵢ · z(legᵢ)` over four legs — P2, P3, **abstract**, **lexical**. **Default since 2026-08-23 is `abstract` alone (0 / 0 / 1 / 0).** The causal leg was removed the same day along with its column.
   - Every leg is **z-normalised** first (`PUZZLE_ZNORM`, default on). Legs are on incomparable scales: the cosine legs measure mean ≈0.45 / std ≈0.055, the lexical leg's `ts_rank_cd` measures 1.4–3.8 / std 0.47. Raw summation would let lexical dictate the order regardless of its weight. ([Bruch et al., TOIS 2023](https://arxiv.org/abs/2210.11934): the *choice* of normalisation is rank-equivalent; having one is what matters.)
   - Papers a leg did not return are imputed **one step below that leg's weakest retrieved item**, not `0.0`. Raw-0 imputation asserted "orthogonal" and made the fused score depend on which top-k each leg happened to return.
   - `abstract` and `lexical` were added 2026-07-30 (migration 014). Fusion gains come from combining *different kinds* of signal — Mercury measured dense-alone recall@100 0.7237 → 0.7874 adding lexical → 0.8473 adding SPECTER. The three original legs are all BGE embeddings of overlapping text (measured pairwise Spearman 0.61–0.78).
   - **The weights are now measured, and the old ones were an artefact.** The `0.45/0.55` shipped until 2026-08-23 came from `weight_sweep.py` maximising `mech_acc`, which is circular: `vector_p3` embeds a sentence that is a pure function of `mechanism_family`, so the objective rewarded the leg encoding its own answer. Re-measured against 26,692 cross-domain co-citation positives with no LLM judge (`cocitation_weight_sweep.py`): the raw abstract alone scores recall@100 **0.1615** against `0.45/0.55`'s **0.1194** — +35% relative, p = 0.017. P3 alone scores 0.1038, *significantly worse* than the baseline it dominated (p = 0.003). 200 random draws across the simplex beat single-leg abstract by 1.3%, with the winner putting 75% of its weight on abstract. `abstract` is now the default.
   - **What that does and does not mean.** P2 and P3 carry zero *ranking* weight; they are still fetched and still returned as `score_p2`/`score_p3`, and `pass_3` still drives the mechanism family, the routing chip and the analogy text in the UI. The domain-neutral space stopped ranking; it did not stop explaining.
   - **Caveat on the figure.** The benchmark scored full-corpus with no top-k truncation, while this server fuses truncated top-k lists. The *ordering* is what was significance-tested; 0.1615 is an upper bound on what the live path realises.
5. Optional **reranker** (default off; an experiment that was closed — net negative).
6. **Domain cap:** ≤ `MAX_PER_DOMAIN=3` per domain so no field floods results.
7. Enrich (titles/abstracts/structured fields) + optional DeepSeek explanation.

Scoring/diagnostic fields are echoed in the `/query` response `scoring` block (preset, weights, qnorm_mode/phrase/blend, rerank_mode, domain_cap).

## 5. Environment-flag reference (all default to the shipped config)

| Flag | Default | Effect |
|---|---|---|
| `PUZZLE_QNORM` | `family` | Query-side normalization mode: `off` \| `family` \| `phrase`. |
| `PUZZLE_QNORM_BLEND` | `0.7` | P3 vector = (1-b)·raw + b·phrase. 1.0 = full replace, 0.0 = raw. |
| `PUZZLE_FUSION` | `abstract` | Fusion preset: `abstract` (abstract 1.0 — **the measured default**) \| `baseline` (P2 0.45 / P3 0.55 — the config shipped until 2026-08-23, kept so the A/B harnesses in `experiments/` still isolate what they were written to isolate) \| `multikind` (**starting point, not tuned**). `balanced` and `causal_max` were removed with the causal leg. |
| `PUZZLE_W_P2` / `_P3` / `_ABSTRACT` / `_LEXICAL` | — | Per-leg weight overrides (floats). `_CAUSAL` is gone. |
| `PUZZLE_ZNORM` | `on` | z-normalise each leg before fusing. Required once a non-cosine leg (lexical) carries weight. |
| `PUZZLE_RERANK` | `off` | Cross-encoder reranker: `off` \| `cross_encoder`. (`llm` not implemented.) |
| `PUZZLE_RERANK_ALPHA` | `1.0` | Rerank blend weight when on. |
| `PUZZLE_TIEBREAK` | `on` | Reorder only exactly-tied fused scores by abstract-vector cosine (was P1 causal until 2026-08-23) + give distinct display scores. Ranking-preserving (non-tied order/scores unchanged); fixes the P3-collapse "0.45 tie." A/B: held 26/28, mech 0.921. |
| `PUZZLE_FILL_LEGS` | `off` | **Rejected experiment.** Backfilled true cosine for missing legs; regressed cross-domain (26/28→24/28, A2 5 domains→1). Left in tree as a documented dead-end. |
| `rewrite` (per-request) | `false` | DeepSeek query rewrite before embedding (negation/counterfactual). |
| `debug_pool` (per-request) | `false` | Return the pre-cap/pre-rerank candidate-pool families (diagnostic). |

## 6. Database

Supabase (Postgres 17 + pgvector, HNSW). Tables: `papers`, `pass_1`, `pass_2`,
`pass_3`, `embeddings`, plus `search_history`, `result_feedback` and three log
tables. RPCs: `match_papers`, `match_papers_p3` (plpgsql, `SET LOCAL
hnsw.ef_search = 200`), `match_papers_abstract` and `match_papers_lexical`.
`migrations/000_schema.sql` is the authoritative definition.

## 7. Key design decisions

- **P3 is intentionally collapsed** to domain-neutral phrases — that collapse is what creates the cross-domain property. The cost is that a single phrase can be brittle/ambiguous; qnorm (query→same phrase vocabulary) is the current mitigation.
- **Fusion, not replacement:** P2 (topical precision) + P3 (domain-neutral mechanism) together; P2 alone clusters by field, P3 alone is the cross-domain signal.
- **Deterministic where possible:** PHRASE_MAP and canonical sentences are deterministic; only extraction/classification/rewrite use the LLM.

## 8. Known limitations (current)

- **Single-phrase brittleness:** P3 routes via one phrase; small wording changes can flip the bucket. The durable fix is multi-vector matching (Stage 2 — see `RESEARCH_external_solutions_2026-06-08.md`).
- **feedback & adaptive opt out of qnorm:** no distinct neutral phrase yet (feedback shares threshold's; adaptive's are single-domain). Phrase hygiene (`P3_family_discriminative_phrases.md`) would unblock them.
- **Thin families / corpus gaps:** hierarchical-load (H7), oscillatory, network depth.
- **Ontology boundary:** cascade/threshold/network genuinely blur — an expert decision, not an engineering one.
