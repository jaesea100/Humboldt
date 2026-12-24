"""Compute descriptive checks and a readable evaluation summary from frozen outputs."""
import json
from statistics import mean
import numpy as np
from scientific_inputs import ROOT, BASE, SCH, inputs
from scientific_benchmark import lock
from scientific_embed import key

NAMES={'bge':'BGE','specter':'SPECTER2','structured':'BGE + structured reranking'}


def check(task):
    d=json.loads((ROOT/f'{task}_results.json').read_text())
    assert d['signature']==lock()
    rows=d['rows']
    questions,docs=inputs(task)
    assert [r['query'] for r in rows]==list(questions)
    for r in rows:
        for k in NAMES:
            m=r[k]
            assert 1<=m['rank']<=r['size']
            assert m['rr']==1/m['rank'] and m['hit10']==(m['rank']<=10)
        assert (r['bge']['rank']<=50)==(r['structured']['rank']<=50)
        if r['bge']['rank']>50: assert r['bge']['rank']==r['structured']['rank']
    return rows


def pvalue(x):
    return '<0.0001' if x<.0001 else f'{x:.4f}'


def main():
    tests=json.loads((ROOT/'comparisons.json').read_text())
    assert len(tests)==4
    lines=['# Scientific retrieval comparison','',
           'The primary comparisons use the same questions and candidate papers for each model. The baseline is BGE-large-en-v1.5. SPECTER2 uses the ad hoc adapter for queries, the proximity adapter for papers and Euclidean distance between CLS vectors. Structured reranking uses the baseline order plus MiniLM passage similarity. It extracts problem, method, constraint and outcome sentences. It does not establish that two causal mechanisms match.',
           '','| Sample and primary measure | Alternative | BGE | Alternative score | Difference [95% CI] | Raw p | Holm p |',
           '|---|---|---:|---:|---:|---:|---:|']
    for t in tests:
        cpr=t['task']=='cpr'
        fmt=(lambda x:f'{x*100:.1f}%') if cpr else (lambda x:f'{x:.4f}')
        delta=(lambda x:f'{x*100:+.1f}') if cpr else (lambda x:f'{x:+.4f}')
        lo,hi=t['ci95']
        label='CPR hit@10' if cpr else 'ScholarCatalyst MRR'
        lines.append(f"| {label} | {NAMES[t['model']]} | {fmt(t['b'])} | {fmt(t['a'])} | {delta(t['delta'])} [{delta(lo)}, {delta(hi)}] | {pvalue(t['p'])} | {pvalue(t['holm'])} |")
    lines+=['','CPR differences are percentage points. MRR is the mean of the reciprocal of the first relevant rank. Higher values are better. Confidence intervals are pointwise paired bootstrap intervals with 20,000 draws. The CPR analysis resamples fields and uses exact two-sided field swaps. The ScholarCatalyst analysis resamples projects and uses 200,000 random two-sided project swaps with a plus-one correction. Shared authors and candidates can create dependence. Holm correction covers the four primary tests.']
    for task,title in [('cpr','CPR · 296 reused questions'),('scholar','ScholarCatalyst · 175 reserved projects')]:
        rows=check(task)
        for t in tests:
            if t['task']!=task:continue
            assert np.isclose(t['a'],mean(r[t['model']][t['metric']] for r in rows))
            assert np.isclose(t['b'],mean(r['bge'][t['metric']] for r in rows))
        lines+=['','## '+title,'','| Method | First | Top 10 | MRR | nDCG@5 |','|---|---:|---:|---:|---:|']
        for k,name in NAMES.items():
            ms=[r[k] for r in rows]
            lines.append(f"| {name} | {sum(m['hit1'] for m in ms)} | {sum(m['hit10'] for m in ms)} | {mean(m['rr'] for m in ms):.4f} | {mean(m['ndcg5'] for m in ms):.4f} |")
        if task=='cpr':
            lines+=['','Each question searched the same 1,184 papers. The designated target is the only known positive for that question. The BGE top 50 contained 268 targets. Reranking moved five into the top 10 and three out. This is an exploratory stress test on reused training questions. No date filter was applied. It is not the official CPR evaluation.']
        else:
            lines+=['','The 32 development projects were excluded. Each question was evaluated only on its supplied pool of author-identified inspirations and topical distractors (7–19 candidates). All candidates fit inside the reranking limit. The model did not receive author rationales. This evaluates ordering within judged pools, not retrieval from the full historical corpus.']
    lines+=['','## Reproduction','',
            'The protocol and code fingerprints are in `data/scientific/protocol.json`. Run `scientific_embed.py` with arguments `cpr specter`, `scholar specter` in Mercury’s Python environment and `scholar bge` in Puzzle’s. CPR BGE uses the earlier replication cache. Use Mercury for `verify_scientific.py`. Use Puzzle for `scientific_benchmark.py` with `cpr`, `scholar`, then `report`. Existing result files are protected. Run `scientific_report.py` to regenerate this summary from saved results.',
            '','Input datasets are [CPR](https://huggingface.co/datasets/CPR-Dataset/CPR-Dataset) and [ScholarCatalyst](https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst). ScholarCatalyst is licensed CC BY-NC 4.0.']
    (BASE.parent/'SCIENTIFIC_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
