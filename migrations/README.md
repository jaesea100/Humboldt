# migrations/

Written for Postgres 17 with `pgvector`. Apply via the Supabase SQL editor or CLI.

## Apply in this order

```
000_schema.sql      <- start here on an empty database
001 … 014           <- then these, in numeric order
```

`000_schema.sql` is the bootstrap: extensions, all ten tables, indexes, RLS, and
the retrieval RPCs. It exists because **001–014 only ever `ALTER` the core
tables — none of them `CREATE` them.** The original schema was built by hand in
the Supabase dashboard and never captured, so applying `001` to a fresh project
used to fail with `relation "papers" does not exist`.

`000` was read back out of the live database rather than reconstructed from
memory, and both steps are verified: it applies to an empty Postgres 16 +
pgvector database with `ON_ERROR_STOP=1`, then all thirteen numbered migrations
apply cleanly on top of it, and the result matches production exactly — same 10
tables, same 112 columns, same 9 project functions.

`000` is a snapshot taken *after* 001–014 had been applied, so re-running them is
a no-op — every one is written with `IF NOT EXISTS` or `CREATE OR REPLACE`.
Applying them anyway keeps the numbering honest and preserves the reasoning each
one documents.

## The change history

| # | What it does |
|---|---|
| 001 | Sets `hnsw.ef_search` per-transaction inside the match RPCs. `ALTER DATABASE` is blocked on managed Supabase, so the setting is baked into each `plpgsql` function with `SET LOCAL`. |
| 002 | Drops the unused IVFFlat indexes left from before the HNSW switch. |
| 003 | `match_papers_causal` — vector search over the causal-summary space. |
| 004 | Result-feedback table. |
| 005 | Hardens `search_path` on every function (Supabase security advisory). |
| 006–007 | SPECTER2 vector columns and their match RPCs. |
| 008 | Provenance and request logging (`connection_log`, `query_log`). |
| 009–010 | Grounding flags and reflection-retry tracking on the extraction tables. |
| 012 | Trigram indexes on title/DOI for exact-match retrieval. |
| 013 | Extended paper metadata (journal, authors, open-access). |
| 014 | The abstract and lexical retrieval legs. |

*(The numbering skips 011 — no such file appears anywhere in the project history.)*

## Not in `000`

- **The corpus.** ~13,500 papers of derived data lives in these tables. It is not
  in this repository and cannot be; see README §7.
- **`*_backup_2026_07_04`.** An operational snapshot from a re-ingest, not schema.
- **The `*_backup()` RPC variants** that read those tables.
