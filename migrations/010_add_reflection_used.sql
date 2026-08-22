-- migrations/010_add_reflection_used.sql
-- Per-row reflection-retry marker (2026-07-03).
-- Spec: docs/decisions/MEASUREMENT_PLAN_extraction_changes_2026-07-03.md Task 0
--
-- Splits reflection-recovered rows from first-attempt successes so fidelity
-- (Task 2 of the measurement plan) can be measured per-group. The run-summary
-- counters in pass1.py are aggregate only; this is what makes it queryable
-- per-row, going forward. Not backfillable — the 24 rows inserted before this
-- column existed have no record of which path produced them.

ALTER TABLE pass_1 ADD COLUMN IF NOT EXISTS reflection_used BOOLEAN DEFAULT false;

-- ROLLBACK:
--   ALTER TABLE pass_1 DROP COLUMN IF EXISTS reflection_used;
