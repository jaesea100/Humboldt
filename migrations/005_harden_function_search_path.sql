-- 005_harden_function_search_path.sql
-- 2026-06-18 — SECURITY_AUDIT_AND_PROMPT.md P2 #9
--
-- The Supabase security advisor flagged 5 functions with a "role mutable
-- search_path" (lint 0011_function_search_path_mutable). A mutable search_path
-- lets the resolution context vary by caller role, which is a (low) injection
-- surface. Each function references only objects in `public` (the `embeddings`
-- table, the pgvector `<=>` operator and `vector` type — pgvector is installed
-- in public on this project — and the `hnsw.ef_search` GUC, which is schema-
-- independent), so pinning search_path to `public` is non-breaking.
--
-- Verified after apply: get_null_vector_p3_ids() still executes (returned a row
-- count), i.e. table/operator resolution is intact.
--
-- Applied to project emaurudvdumnzyiyujvw via Supabase migration
-- "harden_function_search_path" on 2026-06-18. This file is the repo copy.

alter function public.match_papers(vector, integer)            set search_path = public;
alter function public.match_papers_p3(vector, integer)         set search_path = public;
alter function public.match_papers_causal(vector, integer)     set search_path = public;
alter function public.set_hnsw_ef_search(integer)              set search_path = public;
alter function public.get_null_vector_p3_ids()                 set search_path = public;
