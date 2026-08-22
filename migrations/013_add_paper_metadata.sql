-- 013_add_paper_metadata.sql — journal / author / open-access metadata (§8, §11, §12).
--
-- The papers table stored only paper_id/title/abstract/domain/doi/year/source
-- (the ingest gap flagged in web/lib/api.ts). This adds venue, author, and
-- open-access fields, all pulled from the SAME OpenAlex works response ingest.py
-- already consumes (primary_location.source, authorships, open_access) plus a
-- venue-level citation metric from the OpenAlex sources endpoint.
--
-- These are SECONDARY, filterable signals — deliberately NOT folded into the
-- similarity score (PRODUCT.md: scores/domains/mechanisms are the primary visual
-- language; journal prestige must not masquerade as mechanism-match quality).
--
-- Backfill for existing rows: experiments/backfill_paper_metadata.py.
-- STATUS: applied to production 2026-07-10.

ALTER TABLE papers ADD COLUMN IF NOT EXISTS journal          text;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS publisher        text;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS venue_type       text;   -- journal | conference | ...
ALTER TABLE papers ADD COLUMN IF NOT EXISTS venue_citedness  real;   -- OpenAlex 2yr mean citedness
ALTER TABLE papers ADD COLUMN IF NOT EXISTS is_oa            boolean;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS oa_status        text;   -- gold | green | hybrid | bronze | closed
ALTER TABLE papers ADD COLUMN IF NOT EXISTS oa_url           text;   -- link to a free full text, when any
ALTER TABLE papers ADD COLUMN IF NOT EXISTS authors          jsonb;  -- ordered list of author display names
