"""Paired 95% intervals and two-sided sign-flip tests for the frozen CPR ranking."""
from collections import defaultdict
import json
from math import comb
import numpy as np
from scipy.stats import binomtest
from cpr_replication import PLAN, RESULT
from cpr_transfer import LOCK, REPORT, identity
from cpr_balanced import DATA, digest

SEED = 20261221
METRICS = ('top1','rr','pairwise','q_side','pos_side','other')


def sums(v):
    out=np.zeros(1)
    for value in v:
        out=np.concatenate([out+value,out-value])
    return out


def exact_flip(v):
    # Count both tails of the exact distribution without allocating 2**26 items.
    v=np.asarray(v,dtype=float)
    if not np.isfinite(v).all() or not 1<=len(v)<=34:
        raise ValueError('Expected 1 to 34 finite paired units')
    threshold=abs(v.sum())-1e-10
    if threshold<=0: return 1.
    a=sums(v[::2])
    b=np.sort(sums(v[1::2]))
    upper=(len(b)-np.searchsorted(b,threshold-a,side='left')).sum()
    return float(2*upper/(len(a)*len(b)))


def holm(tests):
    ordered=sorted(tests,key=lambda t:t['p'])
    adj=0
    for j,t in enumerate(ordered):
        adj=max(adj,min(1.,t['p']*(len(ordered)-j)))
        t['holm']=adj


def paired(a,b,fields):
    a=np.asarray(a,dtype=float)
    b=np.asarray(b,dtype=float)
    if not (len(a)==len(b)==len(fields)) or not np.isfinite([a,b]).all():
        raise ValueError('Incomplete pair')
    groups=defaultdict(list)
    for j,f in enumerate(fields): groups[f].append(j)
    totals=np.array([[len(js),a[js].sum(),b[js].sum()] for js in groups.values()])
    draws=np.random.default_rng(SEED).integers(len(groups),size=(20000,len(groups)))
    n,x,y=totals[draws].sum(axis=1).T
    ci=lambda t: np.percentile(t,[2.5,97.5]).tolist()
    return dict(n=len(a),clusters=len(groups),a=float(a.mean()),b=float(b.mean()),
                a95=ci(x/n),b95=ci(y/n),delta=float((a-b).mean()),ci95=ci((x-y)/n),
                p=exact_flip(totals[:,1]-totals[:,2]))


def analyze(rows):
    fields=[r['field'] for r in rows]
    tests=[]
    for base in ('bge','title'):
        for metric in METRICS:
            a=[r['transfer'][metric] for r in rows]
            b=[r[base][metric] for r in rows]
            t=dict(baseline=base,metric=metric,**paired(a,b,fields))
            if metric=='top1' and set(a+b)<={0,1}:
                w=sum(x>y for x,y in zip(a,b))
                l=sum(x<y for x,y in zip(a,b))
                t.update(gained=w,lost=l,mcnemar=float(binomtest(w,w+l).pvalue) if w+l else 1.)
            tests.append(t)
    successes=[r['transfer']['top1'] for r in rows]
    assert set(successes)<={0,1}
    chance=paired(successes,[.25]*len(rows),fields)
    chance['p']=float(binomtest(int(sum(successes)),len(rows),.25).pvalue)
    chance.update(metric='top1',baseline='independent random guesses')
    tests.append(chance)
    holm(tests[1:])
    return tests


def verify():
    assert json.loads(LOCK.read_text())['sha256']==identity()
    orig=json.loads(REPORT.read_text())
    assert orig['lock_sha256']==digest(LOCK.read_text())
    old=analyze(orig['rows'])
    for t in old:
        if t['baseline'] in ('title','bge') and t['metric'] in ('top1','q_side'):
            assert np.allclose(orig['comparisons'][t['baseline']][t['metric']]['interval'],t['ci95'])
    return old


def main():
    original=verify()
    plan=json.loads(PLAN.read_text())
    result=json.loads(RESULT.read_text())
    assert plan['model']==digest(LOCK.read_text()) and result['plan']==digest(PLAN.read_text())
    assert [(r['query_id'],r['field']) for r in plan['items']]==[(r['query_id'],r['field']) for r in result['rows']]
    tests=analyze(result['rows'])
    out=dict(protocol=plan['inference'],seed=SEED,original=original,replication=tests,
             notes='Pointwise paired percentile intervals. Exact two-sided field sign flips assume exchangeability within each paired field under the null. Independent random guessing uses exact binomial p. Holm over all 12 secondary comparisons within each sample. McNemar sensitivity assumes independent questions.')
    (DATA/'significance.json').write_text(json.dumps(out,indent=2)+'\n')
    for t in tests:
        print(t['baseline'],t['metric'],*[round(t[x],5) for x in ('a','b','delta')],np.round(t['ci95'],5),t['p'],t.get('holm'))
    print(tests[0])


if __name__=='__main__': main()
