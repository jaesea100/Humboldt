# Humboldt

**A search engine that finds papers sharing a causal *mechanism* with your question — from fields that never cite each other.**

Ask it about a trophic cascade in ecology and it surfaces a signalling cascade in immunology and crack propagation in materials science. Not because those papers share words or citations, but because they share a *structure*: a small perturbation amplifying through a coupled system until something gives.

<p align="center">
  <img src="docs/images/hero.png" width="100%" alt="Humboldt landing page — a world map rendered in glyphs">
</p>

> **Repository status.** This is a working research prototype, not a shipped product. It is public as a portfolio piece. The most interesting thing in here is not the code — it is [what happened when I built an honest benchmark and it falsified my own core design premise](#4-what-the-measurements-said). Codename in the source is `puzzle`; the product name is Humboldt.

---

## Contents

1. [The problem](#1-the-problem)
2. [What it looks like](#2-what-it-looks-like)
3. [How it works — the data pipeline](#3-how-it-works--the-data-pipeline)
4. [What the measurements said](#4-what-the-measurements-said)
5. [How it is evaluated](#5-how-it-is-evaluated)
6. [Repository map](#6-repository-map)
7. [Running it locally](#7-running-it-locally)

---

## 1. The problem

The most valuable idea for your research problem is often sitting in a field you have never read, described in vocabulary you would never search for. An epidemiologist modelling herd immunity and a materials scientist modelling percolation threshold are studying the same mathematical object under two vocabularies that share almost no words.

Every existing tool makes this *harder*, because every existing tool retrieves on the thing that differs:

| Tool | Retrieves on | Why it fails here |
|---|---|---|
| Google Scholar, PubMed | shared vocabulary | different fields use different words for the same mechanism |
| Semantic Scholar, SPECTER | topical embedding | topical similarity *is* field similarity — it clusters by discipline |
| Connected Papers, citation graphs | shared citations | fields that never cite each other have no path between them |

Humboldt's bet was that you can strip a paper down to a **domain-neutral description of its causal mechanism**, embed *that*, and retrieve on structure instead of subject matter.

## 2. What it looks like

<p align="center">
  <img src="docs/images/search.png" width="100%" alt="The search entry screen">
</p>

You describe a mechanism in your own words. Three retrieval modes are exposed
deliberately, because they answer different questions:

- **Topical** — papers on your exact subject. What every other tool gives you.
- **Structural** — papers sharing your mechanism, ignoring subject matter. The cross-domain view.
- **Fused** — a weighted combination, the default.

<p align="center">
  <img src="docs/images/results.png" width="100%" alt="Structural results: one ecology paper and four cross-domain bridges">
</p>

Structural mode on *"trophic cascade propagation in food webs."* The top hit is
in the query's own field; the four beneath it are the bridges — epidemiology,
psycholinguistics, materials science, social dynamics — each with the analogy
stated rather than implied. A lexical network losing a semantic hub and a
composite shedding load off a failed fibre are the same structure as a food web
losing a keystone species, and the system says so in those words.

The right-hand panel is the honesty layer: what fraction of results actually
crossed a field boundary, which fields were bridged into, how the mechanisms
cluster, and the year spread. Domain shorthand is expanded inline
(`CNS` → central nervous system) so the query that ran is the query you meant.

<p align="center">
  <img src="docs/images/graph.png" width="100%" alt="The same result set as a bridge graph, coloured by field">
</p>

The same result set as a graph — the query at the centre, each match a node
coloured by its field. It answers "how far did this actually reach?" faster
than a ranked list can.

> *All three screenshots are rendered against the local fixture set in
> [`web/lib/devMock.ts`](web/lib/devMock.ts), so authors and journals read as
> placeholders. The hosted backend needs a populated database and is not
> currently deployed. Layout, routing, retrieval modes, the analytics panel and
> the graph are the real UI.*

## 3. How it works — the data pipeline

The hard part of this project was never the search. It was turning 13,500 unstructured abstracts into something with enough structure to query — and then measuring honestly enough to find out that the structure was not what made retrieval work.

```
OpenAlex API
  │
  ├─ ingest.py            concept-ID pull, dedup, relevance filtering       →  papers
  │                       (a trained classifier decides "is this paper
  │                        actually about a mechanism?" — AUC 0.94–0.96)
  │
  ├─ pass1.py             faithful causal extraction: what causes what,     →  pass_1
  │                       in the paper's own terms. Temperature 0.0,
  │                       schema-validated, spend-capped, with a
  │                       hallucination guard (grounding_check.py) that
  │                       fuzzy-matches every extracted claim back to
  │                       the source abstract.
  │
  ├─ pass2.py             ontology labels + a deterministic canonical       →  pass_2
  │                       sentence built from those labels
  │
  ├─ pass3.py             mechanism family (1 of 10) + structural           →  pass_3
  │                       principle, then a deterministic phrase-map
  │                       lookup to a domain-neutral phrase
  │
  ├─ embed_*.py           vectorise each representation                     →  embeddings
  │
  └─ server.py            FastAPI: five-leg retrieval, z-normalised
                          fusion, per-domain diversity cap
                                        │
                                        └─ web/  Next.js 14 front end
```

**Where the engineering actually is:**

**Schema-constrained LLM extraction.** Three passes over every abstract, each writing to a typed schema (`pass1_schema.py`). LLM output is treated as untrusted input: validated against the schema, spend-capped per run (`PASS_MAX_USD`), and — for pass 1 — checked by `grounding_check.py`, which fuzzy-matches every extracted causal claim back against the source text and flags anything the abstract does not support. Only classification and extraction use the model; the canonical sentences and phrase mappings are deterministic lookups, so the same input always produces the same representation.

**Postgres as the whole data layer.** Supabase (Postgres 17) with `pgvector` and HNSW indexes. Thirteen numbered, reviewed migrations in [`migrations/`](migrations/) — including the one that discovered `hnsw.ef_search` had to be set per-transaction inside a `plpgsql` function because `ALTER DATABASE` is blocked on managed Supabase ([`001_hnsw_ef_search.sql`](migrations/001_hnsw_ef_search.sql)).

**Multi-leg retrieval with normalised fusion.** Four retrieval legs — two dense mechanism vectors, a raw-abstract vector, and a Postgres full-text lexical leg. **Since August 2026 the default weights all sit on the abstract leg**, because that is what the benchmark in §4 measured; the other three are computed and returned but do not rank. (A fifth, a causal-summary vector, was dropped at the same time: it carried weight 0 anyway, and the one configuration that leaned on it measured *worse* than the baseline it was meant to improve.) They live on incomparable scales: the cosine legs measure mean ≈ 0.45 with σ ≈ 0.055; the lexical leg's `ts_rank_cd` measures 1.4–3.8 with σ ≈ 0.47. Summing them raw lets the lexical leg dictate the ranking regardless of its weight, so every leg is z-normalised first. Papers a leg did not return are imputed one step below that leg's weakest retrieved item rather than at 0.0 — imputing zero asserts "definitely irrelevant" and makes the fused score depend on which top-k each leg happened to return.

Full detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 4. What the measurements said

This is the part I would want a reviewer to read.

### The metric I had been tuning against was circular

For months the headline number was `mech_acc` — the fraction of returned papers sharing the query's mechanism family. It went up and to the right. Then I traced what it was actually measuring:

> `vector_p3` is an embedding of `canonical_sentence_p3`, and `canonical_sentence_p3` is a **pure function of `mechanism_family`**. So the objective was rewarding the leg that encodes its own answer, and was maximised by pushing that leg's weight to 1.0 regardless of retrieval quality.

Every tuning decision made against it — including the shipped fusion weights and the query-normalisation feature — rested on a metric that could not fail. Written up in [`docs/research/RESULTS_fusion_weights_cocitation_2026-07-30.md`](docs/research/RESULTS_fusion_weights_cocitation_2026-07-30.md).

### The representation was silently degenerate

`canonical_sentence_p3` had **208 distinct values across 11,434 papers — 1.8% unique.** It was a template over a small closed vocabulary, so 2,246 papers produced byte-identical strings and therefore identical vectors. Retrieval on it measured recall@100 = 0.0404, near chance. By comparison, the pass-2 canonical sentence was 99.8% unique.

This was not a tuning problem and no amount of weight-sweeping would have surfaced it. It took looking at a `COUNT(DISTINCT …)`.

### So I built ground truth that could not be gamed

Positive pairs are `(A, B)` where some later paper C cites **both**, A and B sit in **different** fields, and **neither cites the other**. A human judged them related; it is cross-field by construction; and neither author found it themselves. Built from OpenAlex over the project's own corpus, at $0 cost, with no LLM judge anywhere in the loop.

**3,566 query papers · 26,692 cross-domain positive pairs.**

### And it falsified the core design premise

Recall@100, 200 queries, 9,678-paper pool — every paper that had a complete representation at the time:

| configuration | recall@10 | recall@100 |
|---|---|---|
| **raw abstract only** | **0.0248** | **0.1615** |
| best of 200 random weight draws | 0.0255 | 0.1636 |
| fusion shipped until Aug 2026 (0.45 P2 / 0.55 P3) | 0.0116 | **0.1194** |
| domain-neutral mechanism leg only | 0.0150 | 0.1038 |

- The **raw abstract beats the entire hand-built pipeline by 35% relative** (p = 0.017, paired Wilcoxon). **This is now the shipped default** — the pipeline still produces the mechanism representation, and the UI still explains matches with it, but it no longer sets the ranking.
- The domain-neutral mechanism leg — documented in the source as "the core value prop, weighted highest" — is the **weakest** dense leg (p = 0.003 against baseline), measured *after* the degeneracy was fixed. Fixing it did not make that space competitive; it revealed the space itself was the weak one.
- **Fusion added nothing.** 200 random draws on the weight simplex found +1.3% over a single leg, and the winning draw put 75% of its weight on the abstract anyway. Four of the five legs are embeddings of overlapping text from one encoder (measured pairwise Spearman 0.61–0.78), so they fail the condition under which fusion pays.

The premise is not imaginary — stripping domain vocabulary preserves 56% of cross-field retrieval signal versus 43% of same-field signal, so it *does* selectively protect the cross-domain part. But winning requires retention above 100%, and 56% is not enough. Cross-domain retrieval turned out not to be blocked by domain vocabulary; it works *with* the vocabulary, and stripping it removed signal that was doing the work.

Full write-ups in [`docs/research/`](docs/research/). Every one states its falsification condition up front.

## 5. How it is evaluated

Three generations of evaluation, kept in the repo because the progression is the point:

| generation | what it was | why it was replaced |
|---|---|---|
| **Stress suite** — [`eval/stress_test.py`](eval/stress_test.py) | 28 hand-written queries, LLM-judged mechanism accuracy | Narrow, tuned against for months, and the LLM judge proved untrustworthy twice |
| **Co-citation benchmark** — [`eval/cocitation_weight_sweep.py`](eval/cocitation_weight_sweep.py) | 26,692 cross-domain pairs from real citation behaviour | Current benchmark of record. No LLM in the loop |
| **Human gold set** — [`scripts/build_gold_review_sheet.py`](scripts/build_gold_review_sheet.py) | Sampled query-result pairs exported to a review spreadsheet, scored by a human, read back as JSON | In progress |

Reasoning behind the transition: [`docs/research/RETRIEVAL_TESTING_what_why_how_2026-07-13.md`](docs/research/RETRIEVAL_TESTING_what_why_how_2026-07-13.md).

`bash run_checks.sh` is the pre-ship gate: it boots the server on shipped defaults, runs the stress suite, and runs a hard degeneracy guard that fails the build if any two results come back with identical fused scores.

## 6. Repository map

| Path | What's there |
|---|---|
| `ingest.py`, `pass1.py`, `pass2.py`, `pass3.py`, `embed_*.py` | The pipeline, one file per stage, in execution order |
| `server.py` | FastAPI retrieval service — fusion, query normalisation, diversity cap, explanations |
| `terminology.py`, `grounding_check.py`, `verify_hook.py` | Query expansion, hallucination guard, output verification |
| [`web/`](web/) | Next.js 14 front end — marketing site at `/`, the search tool at `/app` |
| [`migrations/`](migrations/) | `000_schema.sql` is the whole setup; `001`–`016` are the change history behind it |
| [`eval/`](eval/) | Benchmarks. `cocitation_weight_sweep.py` is the one of record; the others are kept as documented dead ends |
| [`tests/`](tests/) | Unit tests — schema thresholds, query expansion, endpoint behaviour |
| [`scripts/`](scripts/) | Corpus health checks, domain audits, gold-benchmark tooling |
| [`experiments/`](experiments/) | Diagnostic probes and A/B harnesses for individual hypotheses |
| [`docs/`](docs/) | Architecture, operations, deployment, and the measurement write-ups |
| [`models/`](models/) | Trained per-domain relevance classifiers (scikit-learn, ~5 KB each) |

## 7. Running it locally

### What you can actually run

Be clear about this before you start, because the answer depends on what you have:

| | Runs standalone? | What you need |
|---|---|---|
| **Front end** (`web/`) | **Yes** | Node only. Set `NEXT_PUBLIC_DEV_BYPASS_AUTH=1` and it renders the full search UI against the fixtures in `lib/devMock.ts` — no backend, no database, no keys. This is how the screenshots above were made. |
| **Backend** (`server.py`) | **Boots** | Python, a ~2 GB dependency install (PyTorch dominates) and a ~1.3 GB model download. It starts and answers `/health` with no corpus, but `/query` needs a populated database to return anything. |
| **Retrieval end to end** | **No** | Needs a Supabase project with the schema *and* a populated corpus. |
| **Pipeline** (`ingest.py` → `pass1-3` → `embed_*`) | **Yes, at a cost** | An OpenAlex pull is free; the three extraction passes are LLM calls over every abstract. Rebuilding the ~13,500-paper corpus is many hours and real API spend. `PASS_MAX_USD` caps a run. |
| **Tests** (`tests/`) | **Yes** | `./venv/bin/pytest` from the repo root. They monkeypatch the LLM and DB, so no credentials and no corpus needed. |
| **Stress suite / benchmarks** (`eval/`) | **No** | Needs a running server against a populated corpus. |

The corpus itself is not in this repository and cannot be — it is 13,529 papers
in Postgres, 11,470 of them carried through all three extraction passes and
embedded. If you want to see the interface, run the front end with
the dev bypass. If you want to read the interesting part, it is
[§4](#4-what-the-measurements-said) and [`docs/research/`](docs/research/), not the
setup steps.

### Setup

Two processes: the Python backend and the Next.js front end.

**Prerequisites:** Python 3.11+, Node 18+, and a Supabase project with `pgvector` enabled.

**1. Secrets.** Copy `.env.example` to `.env` and fill in `SUPABASE_URL`,
`SUPABASE_SERVICE_KEY` and `DEEPSEEK_API_KEY`.

```bash
cp .env.example .env
```

**2. Database.** Apply `migrations/000_schema.sql` in the Supabase SQL editor or
via the CLI. That is the whole setup — do not replay `001`–`016` on top of it;
they are the change history and no longer apply to the current schema.

**3. Backend** — terminal 1, repo root:

```bash
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
./venv/bin/python -m spacy download en_core_web_sm
./venv/bin/uvicorn server:app --port 8000
```

```bash
curl http://localhost:8000/health
```

Calling `./venv/bin/...` directly rather than activating the venv avoids the
`python` vs `python3` problem on macOS, where bare `python` is often absent and
`python3` is the system interpreter with none of these packages installed. If you
see `ModuleNotFoundError: No module named 'sentence_transformers'`, you are
running the system interpreter rather than the venv.

The spaCy model is a separate download from `pip install`. Skipping it does not
crash anything — `grounding_check.py` degrades silently to exact-substring
matching — which is precisely why it is called out here.

**4. Front end** — terminal 2:

```bash
cd web
cp .env.local.example .env.local
npm install
npm run dev
```

Then open **http://localhost:3000/app**.

> **The first `uvicorn` start is slow and looks like a hang.** `PUZZLE_PRELOAD_EMBED`
> defaults to `on`, so the lifespan hook loads `BAAI/bge-large-en-v1.5` at boot —
> roughly 1.3 GB downloaded from HuggingFace the first time, then ~50 s to load on
> every subsequent start. It prints `Loading embedding model (first request only)...`,
> which is a stale message: it happens at startup, not on the first request.
> `PUZZLE_PRELOAD_EMBED=off` restores lazy loading and moves that cost to the
> first query instead.

To run the backend with **no LLM key**, start it with `PUZZLE_QNORM=off uvicorn server:app --port 8000`. To see the front end with **no backend at all**, set `NEXT_PUBLIC_DEV_BYPASS_AUTH=1` in `web/.env.local` — the screenshots above were made that way.

Populating a corpus from scratch is a separate, long-running job: [`docs/guides/RUNBOOK_ingest_to_embed_pipeline.md`](docs/guides/RUNBOOK_ingest_to_embed_pipeline.md).

More: [`docs/OPERATIONS.md`](docs/OPERATIONS.md) · [`docs/DEPLOY.md`](docs/DEPLOY.md) · [`docs/PRODUCT.md`](docs/PRODUCT.md)

---

## License

MIT — see [LICENSE](LICENSE).
