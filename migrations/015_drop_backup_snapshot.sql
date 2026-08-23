-- 015_drop_backup_snapshot.sql — remove the 2026-07-04 re-ingest snapshot.
--
--   Applied 2026-08-23.
--
-- WHY
--   Five tables (papers/pass_1/pass_2/pass_3/embeddings_backup_2026_07_04) held a
--   rollback snapshot taken before a re-ingest. Two reasons to drop them:
--
--   1. SECURITY. All five had Row Level Security DISABLED with no policies, while
--      every live table has RLS on. That left 34,769 rows readable AND writable by
--      the `anon` role — reachable by anyone holding the publishable key, which was
--      committed to a public repository at the time.
--   2. They were superseded. 7,061 rows against a live corpus of 13,529, and the
--      rollback window closed a month earlier.
--
--   Together with 016 this took the database from 1,192 MB to 465 MB.
--
-- server.py's PUZZLE_CORPUS=backup flag, which routed reads here, was removed in
-- the same change.

DROP FUNCTION IF EXISTS public.match_papers_backup(vector, integer);
DROP FUNCTION IF EXISTS public.match_papers_p3_backup(vector, integer);
DROP FUNCTION IF EXISTS public.match_papers_causal_backup(vector, integer);

DROP TABLE IF EXISTS public.embeddings_backup_2026_07_04;
DROP TABLE IF EXISTS public.pass_3_backup_2026_07_04;
DROP TABLE IF EXISTS public.pass_2_backup_2026_07_04;
DROP TABLE IF EXISTS public.pass_1_backup_2026_07_04;
DROP TABLE IF EXISTS public.papers_backup_2026_07_04;
