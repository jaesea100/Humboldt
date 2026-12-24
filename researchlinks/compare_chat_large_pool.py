"""Compare the frozen ChatGPT large-pool run with every saved large-pool baseline."""
import json

from cpr_replication import DIR
from significance import holm, paired


CHAT=DIR/'chat_large_pool/results.json'
LARGE=DIR/'large_pool.json'
SCIENTIFIC=DIR.parent.parent/'scientific/cpr_results.json'
OUT=DIR/'chat_large_pool/comparisons.json'


def main():
    chat=json.loads(CHAT.read_text())['rows']
    large=json.loads(LARGE.read_text())['rows']
    scientific=json.loads(SCIENTIFIC.read_text())['rows']
    by_large={r['query_id']:r for r in large}
    by_science={r['query']:r for r in scientific}
    if set(by_large)!=set(by_science) or set(by_large)!={r['query_id'] for r in chat}:
        raise RuntimeError('Large-pool samples do not align')
    tests=[]
    for metric in ('mrr','hit1'):
        a=[1/r['chat'] if metric=='mrr' else float(r['chat']==1) for r in chat]
        for model in ('specter','structured','transfer','title','tfidf','fusion'):
            if model in ('specter','structured'):
                b=[by_science[r['query_id']][model]['rr' if metric=='mrr' else 'hit1'] for r in chat]
            else:
                b=[1/by_large[r['query_id']][model] if metric=='mrr'
                   else float(by_large[r['query_id']][model]==1) for r in chat]
            tests.append(dict(model=model,metric=metric,
                              **paired(a,b,[r['field'] for r in chat])))
    holm(tests)
    report=dict(scope='Exploratory comparisons of frozen ChatGPT results against all saved methods on the identical 296-question, 1,184-paper pool. Holm correction across 12 comparisons.',tests=tests)
    if OUT.exists():
        if json.loads(OUT.read_text())!=report:raise RuntimeError('Comparison artifact changed')
    else:
        with OUT.open('x') as f:json.dump(report,f,indent=2)
    for t in tests:
        print(t['metric'],t['model'],t['a'],t['b'],t['delta'],t['ci95'],t['p'],t['holm'])


if __name__=='__main__':main()
