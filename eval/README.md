# eval/ — benchmarks

Three generations of evaluation, kept together because the progression matters
more than any single number. See the root `README.md` §5 and
`docs/research/RETRIEVAL_TESTING_what_why_how_2026-07-13.md`.

| File | What it does |
|---|---|
| `stress_test.py` | 28 hand-written cross-domain queries (categories A–H), LLM-judged mechanism accuracy. **Superseded** — narrow, tuned against for months, and the judge proved untrustworthy twice. Kept because `run_checks.sh` still uses it as a regression tripwire. |
| `stress_test_base.py` | Test cases and scoring logic imported by `stress_test.py`. |
| `weight_sweep.py` | Grid search over fusion weights maximising `mech_acc`. **Do not trust its output, and it no longer runs** — the objective is circular (see `docs/research/RESULTS_fusion_weights_cocitation_2026-07-30.md` §0), and the column it read was dropped in migration 016. Kept as the documented dead end. |
| `cocitation_weight_sweep.py` | **Current benchmark of record.** Builds cross-domain ground truth from OpenAlex co-citation (pairs a later paper cites together, from different fields, that do not cite each other), then scores retrieval configurations against it. No LLM judge anywhere. The causal leg was removed from it on 2026-08-23 with the column. |

These four files import each other as siblings, so run them from inside this
directory or via the repository-root paths the shell harnesses use:

```bash
python eval/stress_test.py --server http://localhost:8000 --categories ABCDEFGH --output stress_run
python eval/cocitation_weight_sweep.py --help
```
