"""Write the project evaluation appendix from saved comparisons."""
import json
from significance import DATA
from cpr_balanced import ROOT
from benchmark_intervals import read


def table(items):
    lines=['| Comparison | Outcome | N | First | Second | Difference [95% CI] | p | Holm p |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    def prob(p):
        return '—' if p is None else ('<0.0001' if p<0.0001 else f'{p:.4f}')
    for t in items:
        label=t.get('name') or ('Transfer vs '+t['baseline'])
        lo,hi=t['ci95']
        lines.append(f"| {label} | {t['metric']} | {t['n']} | {100*t['a']:.2f} | {100*t['b']:.2f} | {100*t['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {prob(t['p'])} | {prob(t.get('holm'))} |")
    return '\n'.join(lines)


def main():
    d=read('CPR/significance')
    new=d['replication']
    first=new[0]
    scholar=read('ScholarCatalyst/transfer_check')['tests']
    old=read('legacy_intervals')
    path=ROOT/'EVALUATION.md'
    start='## Paired significance tests'
    text=path.read_text().split(start)[0].rstrip()
    details=f"""
{start}

### Independent replication on unused CPR training questions

**Primary result.** The new ranker placed the labeled paper first 101/296 times (34.1%, 95% CI 27.1–41.1%) versus 65/296 for BGE (22.0%, 95% CI 17.6–26.2%). The paired difference was +12.2 percentage points (95% CI +3.9 to +20.2, two-sided p = 0.0127). The title-only control scored 83/296 (28.0%). Its gap from the new ranker was inconclusive. These results support the combined ranker over BGE on these pools, but cannot isolate a mechanism-specific advantage. BGE truncated 103 of 1,480 inputs. Live search remains unchanged.

The frozen problem-and-method ranker and full-abstract BGE chose among the same four papers per question. The primary outcome was correct first choice. The new ranker gained {first['gained']} correct answers and lost {first['lost']} relative to BGE. The remaining {first['n']-first['gained']-first['lost']} decisions had matching correctness. As a sensitivity check, the question-level exact McNemar test gave p = {first['mcnemar']:.5f} under independent questions.

The 296 unused questions were selected before scoring, with up to 12 per field. Computer science supplied 7 and physics and astronomy supplied 1. Each of the remaining 24 fields supplied 12. The sample depends on available abstracts. The official 151-candidate CPR test remains unscored. Performance on these four-choice pools cannot establish corpus-wide retrieval quality.

All scores and differences below are multiplied by 100. Differences in rates are percentage points. Intervals are pointwise paired 95% percentile intervals from 20,000 draws with seed 20261221. The CPR problem tests resample 26 fields as intact groups, weighting questions equally. The two-sided sign-flip test swaps methods jointly within a field and assumes exchangeability under the null. The independent random-guess comparison uses the exact binomial test. Each sample has one primary test and a Holm correction across the 12 remaining comparisons. Confidence limits and adjusted tests can disagree because they use different procedures.

Top1 measures first place, rr is reciprocal rank, and pairwise is the share of individual distractors beaten. The q_side, pos_side and other columns in the data identify distractors by their CPR categories. The title control uses the fitted MiniLM title features alone.

{table(new)}

### Earlier 104-question sample

{table(d['original'])}

### ScholarCatalyst development check

The same frozen transfer model ranked 32 existing author-labeled pools. Raw refers to full-text BGE with a retrieval prompt, cue to BGE on excerpts, and cross to a cross-encoder. We reused the original baseline scores. The nine comparisons form one exploratory family.

{table(scholar)}

### Earlier model comparisons

These 21 exploratory comparisons use stored per-query scores and a single Holm family. They do not evaluate the new ranker. Except for the field-balanced CPR problem sample, these and ScholarCatalyst resample queries individually. Shared candidate pools can create dependence. Published SOLVENT aggregate percentages lack the original paired rankings for a direct paired significance test. CHIMERA measures excerpt coverage, a different task.

{table(old)}

### Reproduction

Use the project Python environment. Run `cpr_replication.py` to create or resume the fixed sample, then `significance.py`, `scholar_transfer_check.py`, `benchmark_intervals.py` and `significance_report.py`. Split and weight checks protect the frozen comparison. Raw per-query results and confidence bounds are in `data/CPR/replication/results.json`, `data/CPR/significance.json`, `data/ScholarCatalyst/transfer_check.json` and `data/legacy_intervals.json`.
"""
    path.write_text(text+'\n'+details)


if __name__=='__main__': main()
