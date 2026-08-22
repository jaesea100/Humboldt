-- migrations/002_drop_unused_ivfflat.sql
-- Drop the three IVFFlat indexes on supplementary vectors that the live
-- retrieval RPCs (match_papers / match_papers_p3) never use. See
-- OPTIMIZATION_PLAN.md §3.5.2. Frees maintenance_work_mem + write overhead.
--
-- ⚠ PRECONDITION — do NOT run blindly. Confirm idx_scan = 0 first:
--
--   SELECT indexrelname, idx_scan
--   FROM pg_stat_user_indexes
--   WHERE indexrelname IN (
--       'embeddings_vector_mechanism_types_idx',
--       'embeddings_vector_causal_summary_idx',
--       'embeddings_vector_constraints_idx'
--   );
--
-- Also grep the codebase for any RPC that reads these columns before dropping.
-- (Index names below are the expected names — adjust to match \d embeddings.)

DROP INDEX IF EXISTS embeddings_vector_mechanism_types_idx;
DROP INDEX IF EXISTS embeddings_vector_causal_summary_idx;
DROP INDEX IF EXISTS embeddings_vector_constraints_idx;

-- ROLLBACK (recreate as they were — IVFFlat, adjust lists to original):
--   CREATE INDEX embeddings_vector_mechanism_types_idx
--     ON public.embeddings USING ivfflat (vector_mechanism_types vector_cosine_ops) WITH (lists = 100);
--   CREATE INDEX embeddings_vector_causal_summary_idx
--     ON public.embeddings USING ivfflat (vector_causal_summary vector_cosine_ops) WITH (lists = 100);
--   CREATE INDEX embeddings_vector_constraints_idx
--     ON public.embeddings USING ivfflat (vector_constraints vector_cosine_ops) WITH (lists = 100);
