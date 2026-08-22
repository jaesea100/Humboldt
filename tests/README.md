# tests/

```bash
pytest                       # from the repository root
```

`conftest.py` puts the repository root on `sys.path`, because the runnable
modules live flat at the root (mirroring the pipeline stages) while the tests
live here.

| File | Guards |
|---|---|
| `test_pass1_schema.py` | Pass-1 extraction thresholds stay in sync between the schema module and the prompt that enforces them. |
| `test_terminology.py` | Query-time abbreviation expansion fires on domain shorthand and **never** corrupts an ordinary query. |
| `test_explain_endpoint.py` | The lazy `/explain` endpoint makes no LLM call below the 0.40 score floor, and strips internal keys above it. The LLM and DB are monkeypatched — no network, no credentials needed. |
