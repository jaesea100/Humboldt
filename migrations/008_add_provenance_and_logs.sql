-- migrations/008_add_provenance_and_logs.sql
-- Grounding + provenance logging (2026-07-02).
-- Spec: docs/decisions/IMPLEMENTATION_PLAN_grounding_provenance_2026-07-02.md §4
--
-- (1) Provenance columns on the extraction tables (which model / prompt version
--     produced each pass, and when).
-- (2) connection_log: one row per outreach-hook explain->merge->verify chain, so
--     the Expert A-class failure becomes queryable instead of anecdotal.
-- (3) query_log: one row per rewrite_query call, so the known "threshold bias"
--     (SESSION_HANDOFF.md §5c) is measurable.
--
-- Apply once against the Supabase project. Idempotent where possible.

-- ── (1) Provenance columns on extraction tables ────────────────────────────────
ALTER TABLE pass_1 ADD COLUMN IF NOT EXISTS extractor_model TEXT,
                   ADD COLUMN IF NOT EXISTS prompt_version   TEXT,
                   ADD COLUMN IF NOT EXISTS extracted_at     TIMESTAMPTZ DEFAULT now();
ALTER TABLE pass_2 ADD COLUMN IF NOT EXISTS extractor_model TEXT,
                   ADD COLUMN IF NOT EXISTS prompt_version   TEXT,
                   ADD COLUMN IF NOT EXISTS extracted_at     TIMESTAMPTZ DEFAULT now();
ALTER TABLE pass_3 ADD COLUMN IF NOT EXISTS extractor_model TEXT,
                   ADD COLUMN IF NOT EXISTS prompt_version   TEXT,
                   ADD COLUMN IF NOT EXISTS extracted_at     TIMESTAMPTZ DEFAULT now();

-- ── (2) connection_log ─────────────────────────────────────────────────────────
-- Every outreach-hook candidate ever generated, its merge/verify results, and
-- which prompt version produced it.
CREATE TABLE IF NOT EXISTS connection_log (
  id                            BIGSERIAL PRIMARY KEY,
  query_text                    TEXT,
  paper_id                      TEXT,
  status                        TEXT,        -- 'ok' | 'abstained' | 'parse_error'
  connection_raw                JSONB,       -- explain_connection's raw output
  merge_violations              JSONB,       -- from guarded_merge
  verify_verdict                TEXT,        -- 'GROUNDED'|'SURFACE_ONLY'|'UNSUPPORTED_CLAIM'| NULL if not verified
  verify_relevant_differences   JSONB,
  verify_structural_or_surface  TEXT,
  verify_framework_supported    TEXT,
  verify_reason                 TEXT,
  explain_prompt_version        TEXT,
  verify_prompt_version         TEXT,
  created_at                    TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS connection_log_status_idx  ON connection_log (status);
CREATE INDEX IF NOT EXISTS connection_log_verdict_idx ON connection_log (verify_verdict);
CREATE INDEX IF NOT EXISTS connection_log_paper_idx   ON connection_log (paper_id);

-- ── (3) query_log ──────────────────────────────────────────────────────────────
-- Every rewrite_query call, raw vs rewritten, so the known "threshold bias"
-- pattern becomes queryable instead of anecdotal.
CREATE TABLE IF NOT EXISTS query_log (
  id                     BIGSERIAL PRIMARY KEY,
  raw_query              TEXT,
  rewritten_query        TEXT,
  rewrite_prompt_version TEXT,
  created_at             TIMESTAMPTZ DEFAULT now()
);

-- ROLLBACK:
--   DROP TABLE IF EXISTS query_log;
--   DROP TABLE IF EXISTS connection_log;
--   ALTER TABLE pass_1 DROP COLUMN IF EXISTS extractor_model, DROP COLUMN IF EXISTS prompt_version, DROP COLUMN IF EXISTS extracted_at;
--   ALTER TABLE pass_2 DROP COLUMN IF EXISTS extractor_model, DROP COLUMN IF EXISTS prompt_version, DROP COLUMN IF EXISTS extracted_at;
--   ALTER TABLE pass_3 DROP COLUMN IF EXISTS extractor_model, DROP COLUMN IF EXISTS prompt_version, DROP COLUMN IF EXISTS extracted_at;
