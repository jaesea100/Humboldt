"""Fit once on prior sample, lock weights and protocol, then score disjoint CPR examples."""
import hashlib
import json
import sys
from statistics import mean
from collections import defaultdict
import numpy as np
from cpr_balanced import DATA, ROOT, digest, metrics
from cpr_transfer_split import SPLIT, CACHE, load, split, texts
from transfer_rank import FEATURES, REVISION, encoder, features, fit

LOCK=DATA/'transfer_lock.json'
REPORT=DATA/'transfer_results.json'
PROTOCOL = {
    'primary':'First-place rate vs BGE on 104 new CPR train problems, four choices.',
    'secondary':'Win vs query-side distractor, other pairwise rates and reciprocal rank.',
    'control':'MiniLM title similarity and title token overlap, same fit without abstract features.',
    'uncertainty':'Paired resampling of 26 field means with replacement, 20000 draws, seed 20261221.',
    'decision':'Keep experimental unless lower 95% bound for first-place gain exceeds zero and query-side wins improve. No automatic deployment.',
    'scope':'License-selected CPR train diagnostic only. No independent evaluation split score.'
}


def identity():
    files=[ROOT/p for p in ['cpr_balanced.py','cpr_transfer_split.py','transfer_rank.py','representation.py','cpr_transfer.py']]
    files += [SPLIT,DATA/'papers.jsonl',DATA/'train.jsonl']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def inputs(rows,docs):
    return [(r['problem'], [docs[i] for i in r['ids']]) for r in rows]


def field_interval(records, baseline, metric):
    fields=defaultdict(list)
    for r in records:
        fields[r['field']].append(r['transfer'][metric]-r[baseline][metric])
    delta=np.array([mean(v) for v in fields.values()])
    draws=np.random.default_rng(20261221).choice(delta,(20000,len(delta))).mean(axis=1)
    return dict(delta=float(delta.mean()),interval=np.percentile(draws,[2.5,97.5]).tolist())


def run(stage):
    rows,docs=load()
    train,test=split(rows,docs)
    manifest=json.loads(SPLIT.read_text())
    for name,items in [('fit',train),('test',test)]:
        assert manifest[name]==[{x:r[x] for x in ('query_id','ids','field')} for r in items]
    if stage=='fit':
        if LOCK.exists():
            raise FileExistsError(LOCK)
        x=features(encoder(),inputs(train,docs)).reshape(len(train),4,-1)
        lock=dict(protocol=PROTOCOL,sha256=identity(),revision=REVISION,features=FEATURES,
                  weights=fit(x).tolist(),title_weights=fit(x[:,:,[0,3]]).tolist())
        with LOCK.open('x') as f:
            json.dump(lock,f,indent=2)
        print('Locked fit',len(train),len(test))
        return
    if stage!='score':
        raise ValueError('Use fit or score')
    lock=json.loads(LOCK.read_text())
    if lock['sha256']!=identity() or lock['features']!=FEATURES or lock['revision']!=REVISION:
        raise ValueError('Locked comparison changed')
    if REPORT.exists():
        raise FileExistsError(REPORT)
    with np.load(CACHE,allow_pickle=False) as z:
        if z['hashes'].tolist()!=[digest(s) for s in texts(test,docs)]:
            raise ValueError('Wrong BGE inputs')
        vec=z['vectors'].reshape(len(test),5,1024)
        if not np.allclose(np.linalg.norm(vec,axis=2),1,atol=1e-4):
            raise ValueError('Invalid baseline vectors')
        truncated=int(sum(z['lengths']>512))
    x=features(encoder(),inputs(test,docs)).reshape(len(test),4,-1)
    scores=dict(bge=np.einsum('ij,ikj->ik',vec[:,0],vec[:,1:]),
                title=x[:,:,[0,3]] @ lock['title_weights'],transfer=x @ lock['weights'])
    records=[]
    for j,r in enumerate(test):
        records.append(dict(query_id=r['query_id'],field=r['field'],
                            **{k:metrics(v[j]) for k,v in scores.items()}))
    summary={k:{m:mean(r[k][m] for r in records) for m in records[0][k]} for k in scores}
    intervals={b:{metric:field_interval(records,b,metric) for metric in ('top1','q_side')} for b in ('bge','title')}
    result=dict(lock_sha256=digest(LOCK.read_text()),protocol=PROTOCOL,bge_truncated=truncated,
                summary=summary,comparisons=intervals)
    print(json.dumps(result,indent=2))
    with REPORT.open('x') as f:
        json.dump(dict(result,rows=records),f,indent=2)


if __name__=='__main__':
    run(sys.argv[1])
