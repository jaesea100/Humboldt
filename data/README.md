# data/

The corpus itself lives in Postgres, not in git. This directory holds only a
small committed artifact:

| File | What it is |
|---|---|
| `gold_seed_queries.json` | The seed query set for the human gold benchmark. |

Everything else this directory holds at runtime is gitignored and regenerable:
verdict SQLite databases, the relevance-gate embedding cache (`.npy`), and
run outputs under `data/runs/`.
