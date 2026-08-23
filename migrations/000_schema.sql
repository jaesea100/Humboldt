-- ============================================================================
-- 000_schema.sql — bootstrap schema for a fresh Postgres/Supabase project.
--
--   v1.0  2026-08-22
--
-- WHY THIS FILE EXISTS
--   Migrations 001–014 all ALTER the core tables; none of them CREATE the core
--   tables. They were written against a database whose schema had been built by
--   hand in the Supabase dashboard, so the starting point was never captured.
--   Applying 001 to an empty project failed with:
--       ERROR: relation "papers" does not exist
--   This file is that missing starting point, read back out of the live
--   database (Postgres 17.6, pgvector 0.8.0) rather than reconstructed from
--   memory.
--
-- HOW TO APPLY
--   Run this file first, then 001 … 014 in order. Because this snapshot is
--   taken from the database *after* those migrations were applied, re-running
--   them is a no-op — every one of them is written with IF NOT EXISTS or
--   CREATE OR REPLACE. Applying them anyway keeps the numbering honest and
--   preserves the change history they document.
--
-- WHAT IS NOT HERE
--   · The corpus. ~13,500 papers of derived data lives in these tables; it is
--     not in this repository and cannot be. See README §7.
--   · The papers/pass_*/embeddings_backup_2026_07_04 tables. Those are an
--     operational snapshot from a re-ingest, not part of the schema.
--   · The *_backup() RPC variants that read them.
-- ============================================================================

-- ── Extensions ──────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector  WITH SCHEMA public;   -- 0.8.0: vector type, hnsw + ivfflat
CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;   -- 1.6: trigram indexes for title/DOI lookup

-- ── Core pipeline tables ────────────────────────────────────────────────────
-- One row per paper per stage, keyed on the OpenAlex work ID (text, e.g. W2013...).

CREATE TABLE IF NOT EXISTS public.papers (
  paper_id        text PRIMARY KEY,
  title           text,
  abstract        text,
  domain          text,
  doi             text,
  year            integer,
  source          text,
  created_at      timestamp DEFAULT now(),
  journal         text,
  publisher       text,
  venue_type      text,
  venue_citedness real,
  is_oa           boolean,
  oa_status       text,
  oa_url          text,
  authors         jsonb
);

-- Pass 1: faithful causal extraction, in the paper's own terms.
CREATE TABLE IF NOT EXISTS public.pass_1 (
  paper_id        text PRIMARY KEY REFERENCES public.papers(paper_id),
  key_entities    text,
  methods         text,
  results         text,
  limitations     text,
  context         text,
  created_at      timestamp DEFAULT now(),
  extractor_model text,
  prompt_version  text,
  extracted_at    timestamptz DEFAULT now(),
  grounding_flags jsonb,            -- output of grounding_check.py (hallucination guard)
  reflection_used boolean DEFAULT false
);

-- Pass 2: ontology labels + the deterministic canonical sentence built from them.
CREATE TABLE IF NOT EXISTS public.pass_2 (
  paper_id              text PRIMARY KEY REFERENCES public.papers(paper_id),
  system_type           text,
  mechanism_types       text[],
  effect_type           text,
  interaction_type      text,
  causal_summary        text,
  created_at            timestamp DEFAULT now(),
  canonical_sentence    text,
  constraints           text[],
  reasoning_system_type text,
  reasoning_mechanisms  text,
  reasoning_constraints text,
  constraints_text      text,
  extractor_model       text,
  prompt_version        text,
  extracted_at          timestamptz DEFAULT now()
);

-- Pass 3: mechanism family (1 of 10) + the domain-neutral phrase.
CREATE TABLE IF NOT EXISTS public.pass_3 (
  paper_id              text PRIMARY KEY REFERENCES public.papers(paper_id),
  mechanism_family      text,
  system_dynamics       text,
  structural_principle  text,
  domain_neutral_input  text,
  domain_neutral_output text,
  canonical_sentence_p3 text,
  created_at            timestamp DEFAULT now(),
  extractor_model       text,
  prompt_version        text,
  extracted_at          timestamptz DEFAULT now()
);

-- Embeddings. bge-large is 1024-dim and is the shipped default; the specter2
-- columns are 768-dim and belong to the migration that was never completed.
CREATE TABLE IF NOT EXISTS public.embeddings (
  paper_id                       text PRIMARY KEY REFERENCES public.papers(paper_id),
  vector_mechanism_types         vector(1024),
  vector_causal_summary          vector(1024),
  vector_constraints             vector(1024),
  created_at                     timestamp DEFAULT now(),
  vector_canonical               vector(1024),
  vector_p3                      vector(1024),
  vector_canonical_specter2      vector(768),
  vector_p3_specter2             vector(768),
  vector_causal_summary_specter2 vector(768),
  vector_abstract                vector(1024)
);

COMMENT ON COLUMN public.embeddings.vector_p3 IS
  'STALE as of 2026-07-29. canonical_sentence_p3 was backfilled from pass_2.causal_summary (208 -> 11,463 distinct values, 1.8% -> 100% unique) because the old text was a category label shared by up to 2,246 papers, measured at recall@100 = 0.0404. These vectors were built from the OLD text and must be recomputed: set vector_p3 to NULL and re-run embed_p3.py --null-only. See docs/research/RESULTS_crossfield_representation_2026-07-29.md';

COMMENT ON COLUMN public.embeddings.vector_abstract IS
  'BGE-large embedding of papers.abstract. Added 2026-07-29 after measurement showed raw abstracts outperform canonical_sentence on both same-field (0.6378 vs 0.2771) and cross-field (0.2629 vs 0.1484) citation recall@100.';

-- ── Application tables ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.search_history (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES auth.users(id),
  query      text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.result_feedback (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid REFERENCES auth.users(id),
  paper_id   bigint NOT NULL,
  query      text NOT NULL,
  family     text,
  forced     boolean NOT NULL DEFAULT false,
  kind       text NOT NULL CHECK (kind = ANY (ARRAY['wrong_mechanism','not_useful','good'])),
  created_at timestamptz NOT NULL DEFAULT now()
);

-- ── Observability tables ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.connection_log (
  id                          bigserial PRIMARY KEY,
  query_text                  text,
  paper_id                    text,
  status                      text,
  connection_raw              jsonb,
  merge_violations            jsonb,
  verify_verdict              text,
  verify_relevant_differences jsonb,
  verify_structural_or_surface text,
  verify_framework_supported  text,
  verify_reason               text,
  explain_prompt_version      text,
  verify_prompt_version       text,
  created_at                  timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.query_log (
  id                     bigserial PRIMARY KEY,
  raw_query              text,
  rewritten_query        text,
  rewrite_prompt_version text,
  created_at             timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.pass1_rejection_log (
  id                    bigserial PRIMARY KEY,
  paper_id              text,
  domain                text,
  title                 text,
  reason                text,
  field                 text,
  role                  text,
  confidence            text,
  source_span           text,
  finding_text          text,
  pre_reflection_role   text,
  pre_reflection_reason text,
  reflection_attempted  boolean DEFAULT false,
  prompt_version        text,
  rejected_at           timestamptz DEFAULT now()
);

-- ── Indexes ─────────────────────────────────────────────────────────────────
-- HNSW on the two spaces retrieval actually uses. m/ef_construction are the
-- pgvector defaults; query-time ef_search is set per-transaction inside the
-- match RPCs (see 001_hnsw_ef_search.sql for why it cannot be set globally).
CREATE INDEX IF NOT EXISTS embeddings_vector_canonical_hnsw_idx
  ON public.embeddings USING hnsw (vector_canonical vector_cosine_ops) WITH (m='16', ef_construction='64');
CREATE INDEX IF NOT EXISTS embeddings_vector_p3_hnsw_idx
  ON public.embeddings USING hnsw (vector_p3 vector_cosine_ops) WITH (m='16', ef_construction='64');
-- Legacy ivfflat on the causal leg; that leg carries weight 0 by default.
CREATE INDEX IF NOT EXISTS embeddings_vector_causal_summary_idx
  ON public.embeddings USING ivfflat (vector_causal_summary vector_cosine_ops);

-- Full-text (the lexical retrieval leg) and trigram (exact title/DOI lookup).
CREATE INDEX IF NOT EXISTS papers_fulltext_tsv_idx
  ON public.papers USING gin (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(abstract,'')));
CREATE INDEX IF NOT EXISTS papers_title_tsv_idx
  ON public.papers USING gin (to_tsvector('english', title));
CREATE INDEX IF NOT EXISTS papers_title_trgm_idx ON public.papers USING gin (title gin_trgm_ops);
CREATE INDEX IF NOT EXISTS papers_doi_trgm_idx   ON public.papers USING gin (doi   gin_trgm_ops);

CREATE INDEX IF NOT EXISTS connection_log_paper_idx   ON public.connection_log USING btree (paper_id);
CREATE INDEX IF NOT EXISTS connection_log_status_idx  ON public.connection_log USING btree (status);
CREATE INDEX IF NOT EXISTS connection_log_verdict_idx ON public.connection_log USING btree (verify_verdict);
CREATE INDEX IF NOT EXISTS pass1_rejection_log_domain_idx ON public.pass1_rejection_log USING btree (domain);
CREATE INDEX IF NOT EXISTS pass1_rejection_log_paper_idx  ON public.pass1_rejection_log USING btree (paper_id);
CREATE INDEX IF NOT EXISTS pass1_rejection_log_role_idx   ON public.pass1_rejection_log USING btree (role);
CREATE INDEX IF NOT EXISTS result_feedback_kind_idx  ON public.result_feedback USING btree (kind);
CREATE INDEX IF NOT EXISTS result_feedback_paper_idx ON public.result_feedback USING btree (paper_id);
CREATE INDEX IF NOT EXISTS search_history_user_created_idx
  ON public.search_history USING btree (user_id, created_at DESC);

-- ── Row Level Security ──────────────────────────────────────────────────────
-- Corpus and log tables: RLS on with NO policies = deny-all for the anon and
-- authenticated roles. The backend reads them with the service key, which
-- bypasses RLS. This is deliberate: the corpus must never be reachable with the
-- publishable key that ships to the browser.
ALTER TABLE public.papers              ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.pass_1              ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.pass_2              ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.pass_3              ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.embeddings          ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.connection_log      ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.query_log           ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.pass1_rejection_log ENABLE ROW LEVEL SECURITY;

-- Per-user tables: RLS on WITH policies, so a signed-in user reaches only their own rows.
ALTER TABLE public.search_history  ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.result_feedback ENABLE ROW LEVEL SECURITY;

CREATE POLICY "select own history" ON public.search_history
  FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY "insert own history" ON public.search_history
  FOR INSERT WITH CHECK (auth.uid() = user_id);
CREATE POLICY "delete own history" ON public.search_history
  FOR DELETE USING (auth.uid() = user_id);

CREATE POLICY result_feedback_select_own ON public.result_feedback
  FOR SELECT USING (auth.uid() = user_id);
CREATE POLICY result_feedback_insert ON public.result_feedback
  FOR INSERT WITH CHECK ((auth.uid() = user_id) OR (user_id IS NULL));

-- ── Retrieval RPCs ──────────────────────────────────────────────────────────
-- One per retrieval leg. The plpgsql ones SET LOCAL hnsw.ef_search per
-- transaction because ALTER DATABASE is blocked on managed Supabase.

CREATE OR REPLACE FUNCTION public.match_papers(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE plpgsql SET search_path TO 'public'
AS $function$
BEGIN
  SET LOCAL hnsw.ef_search = 200;
  RETURN QUERY
    SELECT e.paper_id, 1 - (e.vector_canonical <=> query_embedding) AS similarity
    FROM embeddings e
    WHERE e.vector_canonical IS NOT NULL
    ORDER BY e.vector_canonical <=> query_embedding
    LIMIT match_count;
END;
$function$;

CREATE OR REPLACE FUNCTION public.match_papers_p3(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE plpgsql SET search_path TO 'public'
AS $function$
BEGIN
  SET LOCAL hnsw.ef_search = 200;
  RETURN QUERY
    SELECT e.paper_id, 1 - (e.vector_p3 <=> query_embedding) AS similarity
    FROM embeddings e
    WHERE e.vector_p3 IS NOT NULL
    ORDER BY e.vector_p3 <=> query_embedding
    LIMIT match_count;
END;
$function$;

CREATE OR REPLACE FUNCTION public.match_papers_causal(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE plpgsql SET search_path TO 'public'
AS $function$
BEGIN
  SET LOCAL hnsw.ef_search = 200;
  RETURN QUERY
    SELECT e.paper_id, 1 - (e.vector_causal_summary <=> query_embedding) AS similarity
    FROM embeddings e
    WHERE e.vector_causal_summary IS NOT NULL
    ORDER BY e.vector_causal_summary <=> query_embedding
    LIMIT match_count;
END;
$function$;

CREATE OR REPLACE FUNCTION public.match_papers_abstract(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql STABLE SET search_path TO 'public'
AS $function$
  SELECT paper_id, 1 - (vector_abstract <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_abstract IS NOT NULL
  ORDER BY vector_abstract <=> query_embedding
  LIMIT match_count;
$function$;

-- Lexical leg. plainto_tsquery ANDs its terms; the & -> | rewrite turns that
-- into an OR so a long natural-language query still matches something.
CREATE OR REPLACE FUNCTION public.match_papers_lexical(query_text text, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE plpgsql STABLE SET search_path TO 'public'
AS $function$
DECLARE
  q tsquery;
BEGIN
  q := nullif(replace(plainto_tsquery('english', query_text)::text, '&', '|'), '')::tsquery;
  IF q IS NULL THEN
    RETURN;
  END IF;
  RETURN QUERY
    SELECT p.paper_id,
           ts_rank_cd(
             to_tsvector('english', coalesce(p.title, '') || ' ' || coalesce(p.abstract, '')),
             q
           )::double precision AS similarity
    FROM papers p
    WHERE to_tsvector('english', coalesce(p.title, '') || ' ' || coalesce(p.abstract, '')) @@ q
    ORDER BY similarity DESC
    LIMIT match_count;
END;
$function$;

-- specter2 variants: reached only when PUZZLE_EMBED_MODEL=specter2.
CREATE OR REPLACE FUNCTION public.match_papers_specter2(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql STABLE SET search_path TO 'public'
AS $function$
  SELECT paper_id, 1 - (vector_canonical_specter2 <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_canonical_specter2 IS NOT NULL
  ORDER BY vector_canonical_specter2 <=> query_embedding
  LIMIT match_count;
$function$;

CREATE OR REPLACE FUNCTION public.match_papers_p3_specter2(query_embedding vector, match_count integer)
 RETURNS TABLE(paper_id text, similarity double precision)
 LANGUAGE sql STABLE SET search_path TO 'public'
AS $function$
  SELECT paper_id, 1 - (vector_p3_specter2 <=> query_embedding) AS similarity
  FROM embeddings
  WHERE vector_p3_specter2 IS NOT NULL
  ORDER BY vector_p3_specter2 <=> query_embedding
  LIMIT match_count;
$function$;

-- ── Utility RPCs ────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION public.get_null_vector_p3_ids()
 RETURNS TABLE(paper_id text)
 LANGUAGE sql STABLE SET search_path TO 'public'
AS $function$
  SELECT paper_id FROM embeddings WHERE vector_p3 IS NULL;
$function$;

CREATE OR REPLACE FUNCTION public.set_hnsw_ef_search(v integer)
 RETURNS void
 LANGUAGE plpgsql SET search_path TO 'public'
AS $function$
BEGIN
    IF v < 40 OR v > 1000 THEN
        RAISE EXCEPTION 'ef_search % out of allowed range [40,1000]', v;
    END IF;
    EXECUTE format('SET hnsw.ef_search = %s', v);
END;
$function$;
