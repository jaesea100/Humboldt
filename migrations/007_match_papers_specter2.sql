-- migrations/007_match_papers_specter2.sql
-- Adds SPECTER2-vector-space equivalents of match_papers / match_papers_p3,
-- reading the *_specter2 columns added in migration 006. Additive and
-- non-destructive — existing match_papers / match_papers_p3 are untouched.
-- Rollback: DROP FUNCTION public.match_papers_specter2(vector, integer);
--           DROP FUNCTION public.match_papers_p3_specter2(vector, integer);

CREATE OR REPLACE FUNCTION public.match_papers_specter2(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql
 STABLE
AS $function$
  SELECT paper_id, 1 - (vector_canonical_specter2 <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_canonical_specter2 IS NOT NULL
  ORDER BY vector_canonical_specter2 <=> query_embedding
  LIMIT match_count;
$function$;

CREATE OR REPLACE FUNCTION public.match_papers_p3_specter2(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql
 STABLE
AS $function$
  SELECT paper_id, 1 - (vector_p3_specter2 <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_p3_specter2 IS NOT NULL
  ORDER BY vector_p3_specter2 <=> query_embedding
  LIMIT match_count;
$function$;
