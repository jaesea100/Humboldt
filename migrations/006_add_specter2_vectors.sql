-- migrations/006_add_specter2_vectors.sql
-- Adds 768-dim SPECTER2 vector columns alongside the existing 1024-dim
-- bge-large columns, mirroring vector_canonical / vector_p3 / vector_causal_summary.
-- Purely additive — no existing column, index, or RPC is touched.
-- Rollback: DROP COLUMN vector_canonical_specter2, vector_p3_specter2, vector_causal_summary_specter2;

ALTER TABLE public.embeddings
  ADD COLUMN IF NOT EXISTS vector_canonical_specter2 vector(768),
  ADD COLUMN IF NOT EXISTS vector_p3_specter2 vector(768),
  ADD COLUMN IF NOT EXISTS vector_causal_summary_specter2 vector(768);

-- No index yet — mirrors migrations/003's approach (exact scan is fine at
-- ~5,265 rows for A/B testing; add an HNSW index only at cutover, Task 8).
