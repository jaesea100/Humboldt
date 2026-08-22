-- 014_lexical_and_abstract_legs.sql
-- 2026-07-30 — adds the two fusion legs the retrieval stack was missing.
--
-- WHY
-- ---
-- Fusion gains come from combining signals of DIFFERENT KINDS, not from
-- reweighting correlated ones. Measured on Mercury's 250-query benchmark:
--
--   dense alone                      recall@100 0.7237
--   RRF(dense, bm25)                            0.7874   (+0.064)
--   RRF(dense, bm25, statement)                 0.8217   (+0.098)
--   RRF(dense, bm25, specter)                   0.8473   (+0.124)
--
-- Puzzle fuses P2 + P3 + causal — three BGE embeddings of overlapping text from
-- one encoder. Measured pairwise Spearman between legs on our own corpus:
-- 0.61-0.78. They are complementary at the margin (top-100 overlap 27-49/100)
-- but they are all the same KIND of signal, and there is no lexical arm at all.
-- Untuned BM25 reached 95% of the dense arm's recall@100 in that same test.
--
-- Separately, `vector_abstract` — the strongest single signal we have measured
-- on real cross-field analogy pairs (recall@10 6.25% vs 1.55% for the
-- domain-stripped statement, co-citation benchmark, 150 queries) — is populated
-- but has never been readable from retrieval. This adds the RPC.
--
-- HONEST NAMING: this is a LEXICAL leg, not literally BM25. Postgres
-- ts_rank_cd is a coverage-density ranking, not Okapi BM25 — same family, not
-- the same formula. The Mercury numbers above used rank_bm25 in Python, so
-- treat them as directional for this leg, not as a prediction.
--
-- Additive and non-destructive: two new functions, one new index, no existing
-- object altered. Rollback:
--   DROP FUNCTION public.match_papers_lexical(text, integer);
--   DROP FUNCTION public.match_papers_abstract(vector, integer);
--   DROP INDEX public.papers_fulltext_tsv_idx;
--
-- NOTE ON INDEXES: migration 012 already indexes to_tsvector(title) for the
-- known-item title lookup. That index does NOT cover abstracts, so it cannot
-- back a lexical retrieval leg. This adds a title+abstract GIN index.
-- vector_abstract has no ANN index (the IVFFlat was dropped in 002), so
-- match_papers_abstract does an exact scan over ~11.5k rows, the same choice
-- 003 made for causal (~tens of ms). If an abstract-weighted fusion ships:
--   CREATE INDEX ON embeddings USING hnsw (vector_abstract vector_cosine_ops)
--     WITH (m=16, ef_construction=64);

-- 1. Full-text index over title + abstract, backing the lexical leg.
CREATE INDEX IF NOT EXISTS papers_fulltext_tsv_idx
  ON public.papers
  USING gin (to_tsvector('english',
                         coalesce(title, '') || ' ' || coalesce(abstract, '')));

-- 2. Lexical retrieval leg.
--    Returns ts_rank_cd, which is UNBOUNDED and on a completely different scale
--    from the cosine legs. The caller MUST normalise before fusing; server.py
--    z-normalises every leg for exactly this reason.
CREATE OR REPLACE FUNCTION public.match_papers_lexical(query_text text,
                                                       match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql
 STABLE
 SET search_path = public
AS $function$
  SELECT p.paper_id,
         ts_rank_cd(
           to_tsvector('english', coalesce(p.title, '') || ' ' || coalesce(p.abstract, '')),
           plainto_tsquery('english', query_text)
         )::double precision AS similarity
  FROM papers p
  WHERE to_tsvector('english', coalesce(p.title, '') || ' ' || coalesce(p.abstract, ''))
        @@ plainto_tsquery('english', query_text)
  ORDER BY similarity DESC
  LIMIT match_count;
$function$;

-- 3. Raw-abstract dense leg.
CREATE OR REPLACE FUNCTION public.match_papers_abstract(query_embedding vector,
                                                        match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql
 STABLE
 SET search_path = public
AS $function$
  SELECT paper_id, 1 - (vector_abstract <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_abstract IS NOT NULL
  ORDER BY vector_abstract <=> query_embedding
  LIMIT match_count;
$function$;
