import json, hashlib
from pathlib import Path
import numpy as np
raw = Path.home() / 'Developer/Mercury/raw'
labels = json.loads((raw / 'humboldt_crossfield_labels.json').read_text())
z = np.load(raw / 'humboldt_live_vectors.npz')
ids = z['ids'].tolist()
ix = {p:i for i,p in enumerate(ids)}
fields = labels['fields']
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
a, c = unit(z['abstract']), unit(z['canonical'])
qs = [q for q in labels['queries'] if q['id'] in ix and fields.get(q['id']) and any(p in ix for p in q['cross'])]
print('eligible queries', len(qs), flush=True)
qa, qc = a[[ix[q['id']] for q in qs]] @ a.T, c[[ix[q['id']] for q in qs]] @ c.T
for weight in [0, .25, .5, .75, 1]:
    measures = {'dev':[], 'holdout':[]}
    for j,q in enumerate(qs):
        scores = weight*qa[j] + (1-weight)*qc[j]
        mask = np.array([fields.get(p) is not None and fields.get(p) != fields[q['id']] for p in ids])
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:50]
        relevant = {ix[p] for p in q['cross'] if p in ix and fields.get(p) and fields.get(p) != fields[q['id']]}
        if not relevant: continue
        split = 'holdout' if int(hashlib.sha1(q['id'].encode()).hexdigest(),16)%5 == 0 else 'dev'
        measures[split].append((len(set(top[:10]) & relevant)/len(relevant),len(set(top) & relevant)/len(relevant)))
    print(weight, {k:(len(v),np.mean(v,axis=0).round(4).tolist()) for k,v in measures.items()}, flush=True)
