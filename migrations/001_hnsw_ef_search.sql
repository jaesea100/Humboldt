-- migrations/001_hnsw_ef_search.sql
-- Raise pgvector HNSW ef_search from the default 40 → 200.
-- See OPTIMIZATION_PLAN.md §3.1.4. Improves recall on rare mechanism families
-- (the long tail behind G2/H7/W4) at negligible latency on a 5,265-vector index.
--
-- TWO ways to apply. Prefer (A) — it is permanent and needs no app plumbing.

-- (A) RECOMMENDED: set it at the database level so every session inherits it.
--     Run once. New connections pick it up automatically.
--     (Substitute the actual database name if not "postgres".)
ALTER DATABASE postgres SET hnsw.ef_search = 200;

-- (B) OPTIONAL: a helper RPC that server_v2.set_ef_search() calls at startup,
--     for environments where (A) is not available (e.g. you cannot ALTER DATABASE).
--     SET (without LOCAL) applies to the current session/connection.
CREATE OR REPLACE FUNCTION set_hnsw_ef_search(v integer)
RETURNS void
LANGUAGE plpgsql
AS $$
BEGIN
    -- guard the range; 200–400 is the usual production band
    IF v < 40 OR v > 1000 THEN
        RAISE EXCEPTION 'ef_search % out of allowed range [40,1000]', v;
    END IF;
    EXECUTE format('SET hnsw.ef_search = %s', v);
END;
$$;

-- Verify (A):
--   SHOW hnsw.ef_search;        -- expect 200 in a fresh session after ALTER DATABASE
-- Verify (B):
--   SELECT set_hnsw_ef_search(200); SHOW hnsw.ef_search;
--
-- ROLLBACK:
--   ALTER DATABASE postgres RESET hnsw.ef_search;
--   DROP FUNCTION IF EXISTS set_hnsw_ef_search(integer);
