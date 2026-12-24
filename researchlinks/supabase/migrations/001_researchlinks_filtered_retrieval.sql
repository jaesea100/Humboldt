-- Optional additive migration for the existing Puzzle/Humboldt Supabase project.
-- No table, extraction record, embedding, or existing RPC is changed.
-- Apply and verify against the live project before enabling the filtered RPC in the API.
CREATE OR REPLACE FUNCTION public.researchlinks_match_papers_abstract(
    query_embedding vector(1024),
    match_count integer,
    excluded_domain text DEFAULT NULL,
    excluded_ids text[] DEFAULT ARRAY[]::text[],
    excluded_abstract text DEFAULT NULL
)
RETURNS TABLE(paper_id text, similarity double precision)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = public
AS $function$
    SELECT p.paper_id,
           1 - (e.vector_abstract <=> query_embedding) AS similarity
    FROM public.embeddings AS e
    JOIN public.papers AS p ON p.paper_id = e.paper_id
    WHERE e.vector_abstract IS NOT NULL
      AND p.abstract IS NOT NULL
      AND btrim(p.abstract) <> ''
      AND (excluded_domain IS NULL OR (p.domain IS NOT NULL AND p.domain <> excluded_domain))
      AND NOT (p.paper_id = ANY(coalesce(excluded_ids, ARRAY[]::text[])))
      AND (excluded_abstract IS NULL OR btrim(p.abstract) <> excluded_abstract)
    ORDER BY e.vector_abstract <=> query_embedding
    LIMIT least(greatest(match_count, 0), 1000);
$function$;

REVOKE ALL ON FUNCTION public.researchlinks_match_papers_abstract(vector, integer, text, text[], text) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.researchlinks_match_papers_abstract(vector, integer, text, text[], text) FROM anon, authenticated;
GRANT EXECUTE ON FUNCTION public.researchlinks_match_papers_abstract(vector, integer, text, text[], text) TO service_role;

-- Rollback, only if intentionally removing this new optional RPC:
-- DROP FUNCTION public.researchlinks_match_papers_abstract(vector, integer, text, text[], text);
