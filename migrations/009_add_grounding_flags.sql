-- migrations/009_add_grounding_flags.sql
-- Non-blocking pass-1 extraction grounding flags (2026-07-02).
-- Spec: docs/decisions/IMPLEMENTATION_PLAN_grounding_provenance_2026-07-02.md §5
--
-- grounding_check.py (deterministic, no LLM) records which claimed spans
-- (key_entities, results) are absent from the source abstract. This is a flag,
-- not a reject: pass2/pass3 normalization is intentional, so ingestion is not
-- gated on it. The ungrounded-span rate is surfaced in stress_test.py.
--
-- SHAPE CHANGE (2026-07-02, EXTRACTION_SCHEMA_GROUNDING_LILLIE_PARSE spec §3):
-- new rows store a nested object {"span": <grounding_check() output or null>,
-- "relational": <relation_grounding_check() output or null>} instead of the
-- original flat {field: [spans]} dict. Rows written before this change keep
-- the flat shape; stress_test.py's diagnostic handles both. No new migration —
-- same JSONB column. If grounding_flags is ever filtered by containment at
-- scale (rather than full-scanned for a rate), add a GIN index:
--   CREATE INDEX pass_1_grounding_flags_gin ON pass_1 USING gin (grounding_flags);

ALTER TABLE pass_1 ADD COLUMN IF NOT EXISTS grounding_flags JSONB;

-- ROLLBACK:
--   ALTER TABLE pass_1 DROP COLUMN IF EXISTS grounding_flags;
