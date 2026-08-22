-- migrations/004_result_feedback.sql
-- Self-serve result feedback capture (2026-06-16).
--
-- Backs the in-product "wrong mechanism / not useful / good match" flags
-- (web/lib/feedback.ts). The point (PRODUCT/§6): let a researcher flag a bad
-- match THEMSELVES, so quality signal scales past someone sitting in every
-- session. The frontend always mirrors to localStorage, so this table is the
-- durable/centralized copy, not a hard dependency.
--
-- Apply once against the Supabase project (emaurudvdumnzyiyujvw).

CREATE TABLE IF NOT EXISTS result_feedback (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    uuid REFERENCES auth.users (id) ON DELETE SET NULL,
    paper_id   bigint NOT NULL,
    query      text   NOT NULL,
    family     text,                       -- routed mechanism family at flag time
    forced     boolean NOT NULL DEFAULT false,  -- was the family user-pinned?
    kind       text   NOT NULL CHECK (kind IN ('wrong_mechanism', 'not_useful', 'good')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS result_feedback_paper_idx ON result_feedback (paper_id);
CREATE INDEX IF NOT EXISTS result_feedback_kind_idx  ON result_feedback (kind);

-- Row-level security: a signed-in user may write their own rows and read them
-- back. Anonymous feedback (user_id IS NULL) is allowed to insert so the flag
-- works before sign-in, but is not readable by clients. Aggregate analysis runs
-- with the service key on the backend, which bypasses RLS.
ALTER TABLE result_feedback ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS result_feedback_insert ON result_feedback;
CREATE POLICY result_feedback_insert ON result_feedback
    FOR INSERT WITH CHECK (
        auth.uid() = user_id OR user_id IS NULL
    );

DROP POLICY IF EXISTS result_feedback_select_own ON result_feedback;
CREATE POLICY result_feedback_select_own ON result_feedback
    FOR SELECT USING (auth.uid() = user_id);

-- ROLLBACK:
--   DROP TABLE IF EXISTS result_feedback;
