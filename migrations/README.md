# migrations/

Numbered, apply in order. Written for Supabase-managed Postgres 17 with
`pgvector`. Apply via the Supabase SQL editor or the Supabase CLI.

| # | What it does |
|---|---|
| 001 | Sets `hnsw.ef_search` per-transaction inside the match RPCs. `ALTER DATABASE` is blocked on managed Supabase, so the setting is baked into each `plpgsql` function with `SET LOCAL`. |
| 002 | Drops the unused IVFFlat indexes left over from before the HNSW switch. |
| 003 | `match_papers_causal` RPC — vector search over the causal-summary space. |
| 004 | Result-feedback table. |
| 005 | Hardens `search_path` on every function (Supabase security advisory). |
| 006–007 | SPECTER2 vector columns and their match RPC. |
| 008 | Provenance and request logging. |
| 009–010 | Grounding flags and reflection-retry tracking on the extraction tables. |
| 012 | Lexical index on title/DOI for exact-match retrieval. |
| 013 | Extended paper metadata columns. |
| 014 | The abstract and lexical retrieval legs. |

*(The numbering skips 011 — no such file appears anywhere in the project history.)*
