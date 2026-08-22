-- 012_title_doi_lexical_index.sql
-- §2 (physiology-professor feedback, 2026-07-10): exact-title / DOI retrieval.
--
-- Context: experiments/title_selfmatch_diagnostic.py showed the vector stack
-- cannot find a paper from its own title — only ~1% rank #1, ~90% never appear
-- in the top-50, and turning qnorm off does not fix it. server.py's
-- lexical_pin_ids() adds a lexical short-circuit that pins an exact/near-exact
-- title or DOI match. These indexes back that lookup:
--   * papers_title_tsv_idx  — GIN over to_tsvector('english', title); backs the
--                             full-text near-title branch (.text_search plfts).
--   * papers_title_trgm_idx — trigram GIN; backs the case-insensitive exact
--                             .ilike("title", q) match (and any future fuzzy).
--   * papers_doi_trgm_idx    — trigram GIN; backs the ILIKE '%<doi core>%' match.
--
-- The short-circuit is FUNCTIONALLY CORRECT without these (a seq scan over
-- ~13,500 rows is fast); this migration is purely a performance optimization and
-- is safe to apply at any time. IF NOT EXISTS makes it idempotent.
--
-- STATUS: applied to production 2026-07-10 (all three indexes verified present).

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE INDEX IF NOT EXISTS papers_title_tsv_idx
    ON papers USING gin (to_tsvector('english', title));

CREATE INDEX IF NOT EXISTS papers_title_trgm_idx
    ON papers USING gin (title gin_trgm_ops);

CREATE INDEX IF NOT EXISTS papers_doi_trgm_idx
    ON papers USING gin (doi gin_trgm_ops);
