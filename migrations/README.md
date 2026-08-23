# migrations/

Written for Postgres 17 with `pgvector`. Apply via the Supabase SQL editor or CLI.

## Setup: apply one file

```
000_schema.sql      <- this is the whole setup
```

Extensions, all ten tables, indexes, RLS, and the retrieval RPCs. It exists
because **001–016 only ever `ALTER` the core tables — none of them `CREATE`
them.** The original schema was built by hand in the Supabase dashboard and never
captured, so applying `001` to a fresh project used to fail with
`relation "papers" does not exist`.

**Do not replay 001–016 on top of `000`.** `000` is a snapshot of the *current*
schema, and the history no longer applies to it — `003` creates an RPC over
`vector_causal_summary` and `005` hardens that RPC, both of which `016` dropped.
Replaying them fails with `column "vector_causal_summary" does not exist`. The
numbered files are the reasoning, not the install path.

`000` was read out of the live database rather than reconstructed, and verified:
it applies to an empty Postgres 16 + pgvector database under `ON_ERROR_STOP=1`
and reproduces production exactly — **10 tables, 106 columns, 9 project
functions reduced to 6**, and an `embeddings` table with the three vectors that
retrieval actually reads.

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
| 015 | Drops the 2026-07-04 backup snapshot — superseded, and it had RLS disabled, leaving 34,769 rows reachable with the publishable key. |
| 016 | Drops six unused vector columns. Three were never read, one carried weight 0 and measured worse than baseline, three had zero rows. Database went 1,192 MB → 465 MB. |

*(The numbering skips 011 — no such file appears anywhere in the project history.)*

## Not in `000`

- **The corpus.** ~13,500 papers of derived data lives in these tables. It is not
  in this repository and cannot be; see README §7.

## Reclaiming space after a column drop

`DROP COLUMN` is metadata-only — vectors live in the TOAST table and are not
freed until the table is physically rewritten. `VACUUM FULL` does that, but it
also rebuilds the HNSW indexes, which pushes it past Supabase's 2-minute
`statement_timeout`, silently. Drop the indexes first:

```sql
DROP INDEX embeddings_vector_canonical_hnsw_idx;
DROP INDEX embeddings_vector_p3_hnsw_idx;
VACUUM FULL public.embeddings;
```

then recreate them (the `CREATE INDEX` statements are at the end of `016`).
`SET statement_timeout` cannot help: it can't share a call with `VACUUM`, and
`VACUUM` cannot run inside a transaction block.
