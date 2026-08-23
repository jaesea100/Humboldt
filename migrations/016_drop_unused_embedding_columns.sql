-- 016_drop_unused_embedding_columns.sql — six vector columns that earned nothing.
--
--   Applied 2026-08-23.
--
-- WHY
--   `embeddings` was 722 MB of a 1,192 MB database, and six of its nine vector
--   columns were dead weight:
--
--   · vector_mechanism_types, vector_constraints — fully populated (11,470 rows
--     each) and never read by any retrieval path. ARCHITECTURE.md had described
--     them as unused since the P2 design settled.
--   · vector_causal_summary — fully populated, but weight 0 under the default
--     preset, and the one configuration that leaned on it (causal_max) measured
--     recall@100 0.1134 against a 0.1194 baseline on the co-citation benchmark.
--     Worse than the thing it was meant to improve. Its only supporting evidence
--     came from weight_sweep.py, whose objective was circular. Regenerable from
--     pass_2.causal_summary if that ever changes.
--   · vector_canonical_specter2, vector_p3_specter2, vector_causal_summary_specter2
--     — ZERO rows populated. The SPECTER2 migration was specified in 006/007 and
--     never run.
--
--   Retrieval keeps vector_canonical (P2), vector_p3 (P3) and vector_abstract.
--
-- RECLAIMING THE SPACE
--   DROP COLUMN is metadata-only: the vectors live in the TOAST table and are not
--   freed until the table is physically rewritten. VACUUM FULL does that, but it
--   also rebuilds the HNSW indexes, which pushed it past the 2-minute
--   statement_timeout on Supabase — silently, twice. Dropping the indexes first
--   made the rewrite finish in seconds:
--
--     DROP INDEX embeddings_vector_canonical_hnsw_idx;
--     DROP INDEX embeddings_vector_p3_hnsw_idx;
--     VACUUM FULL public.embeddings;
--     -- then recreate both, as at the end of this file
--
--   Result: 1,192 MB -> 465 MB, with all 13,529 papers and 11,470 embeddings intact.

DROP FUNCTION IF EXISTS public.match_papers_causal(vector, integer);
DROP FUNCTION IF EXISTS public.match_papers_specter2(vector, integer);
DROP FUNCTION IF EXISTS public.match_papers_p3_specter2(vector, integer);

ALTER TABLE public.embeddings
  DROP COLUMN IF EXISTS vector_causal_summary,
  DROP COLUMN IF EXISTS vector_mechanism_types,
  DROP COLUMN IF EXISTS vector_constraints,
  DROP COLUMN IF EXISTS vector_canonical_specter2,
  DROP COLUMN IF EXISTS vector_p3_specter2,
  DROP COLUMN IF EXISTS vector_causal_summary_specter2;

-- Recreate the HNSW indexes if you dropped them for the rewrite above.
CREATE INDEX IF NOT EXISTS embeddings_vector_canonical_hnsw_idx
  ON public.embeddings USING hnsw (vector_canonical vector_cosine_ops) WITH (m='16', ef_construction='64');
CREATE INDEX IF NOT EXISTS embeddings_vector_p3_hnsw_idx
  ON public.embeddings USING hnsw (vector_p3 vector_cosine_ops) WITH (m='16', ef_construction='64');
