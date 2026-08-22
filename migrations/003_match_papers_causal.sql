-- 003_match_papers_causal.sql
-- Adds a P1/causal-summary vector search RPC, mirroring match_papers_p3.
-- Enables 3-way fusion (P2 + P3 + causal) in server.py behind PUZZLE_FUSION presets.
-- Additive and non-destructive. Rollback: DROP FUNCTION public.match_papers_causal(vector, integer);
--
-- NOTE: vector_causal_summary currently has NO ANN index (the old IVFFlat was
-- dropped in 002). This function therefore does an exact scan over 5,265 rows
-- (~tens of ms — fine for A/B testing). If a causal-weighted fusion wins and
-- ships, add an HNSW index:
--   CREATE INDEX ON embeddings USING hnsw (vector_causal_summary vector_cosine_ops)
--     WITH (m=16, ef_construction=64);

CREATE OR REPLACE FUNCTION public.match_papers_causal(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql
 STABLE
AS $function$
  SELECT paper_id, 1 - (vector_causal_summary <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_causal_summary IS NOT NULL
  ORDER BY vector_causal_summary <=> query_embedding
  LIMIT match_count;
$function$;
