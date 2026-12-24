from representation import evidence_pass
from snapshot_validation import validate_snapshot
import json, re, time
from pathlib import Path
from typing import Literal
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
HOME = Path.home()
ROOT = Path(__file__).parent
RAW = HOME / 'Developer/Mercury/raw'
corpus = {}
with (RAW / 'humboldt_corpus.jsonl').open() as f:
    for line in f:
        p = json.loads(line)
        corpus[p['id']] = p
fields = json.loads((RAW / 'humboldt_crossfield_labels.json').read_text())['fields']
z = np.load(RAW / 'humboldt_live_vectors.npz')
snapshot_ids = validate_snapshot(z['ids'], z['abstract'], z['canonical'])
keep = [i for i,p in enumerate(snapshot_ids) if p in corpus]
if not keep: raise ValueError('No snapshot IDs have corpus records')
ids = [str(z['ids'][i]) for i in keep]
ix = {p:i for i,p in enumerate(ids)}
def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
abstract = normalize(z['abstract'][keep])
canonical = normalize(z['canonical'][keep])
app = FastAPI(title='Research Links', version='0.1')
def paper(pid):
    if pid not in ix: raise HTTPException(404, 'Paper not in indexed corpus')
    p = corpus[pid]
    return {k:p.get(k) for k in ('id','title','abstract','canonical','canonical_p3')} | {'field':fields.get(pid), 'evidence':evidence_pass(p.get('abstract'))['evidence']}
@app.get('/')
def home():
    return FileResponse(ROOT / 'index.html')
@app.get('/api/status')
def status():
    return {'papers':len(ids), 'source':'Mercury Humboldt snapshot', 'scope':'local precomputed corpus', 'excluded_missing_records':len(snapshot_ids)-len(ids)}
@app.get('/api/search')
def search(q: str = Query(min_length=2, max_length=200)):
    terms = re.findall(r'\w+', q.lower())
    if not terms: return []
    hits = []
    for pid in ids:
        p = corpus[pid]
        title = (p.get('title') or '').lower()
        body = (p.get('abstract') or '').lower()
        score = sum(4*(t in title) + (t in body) + 8*(t == pid.lower()) for t in terms)
        if score and all(t in title or t in body or t in pid.lower() for t in terms):
            hits.append((score,pid))
    hits.sort(key=lambda x:(-x[0], corpus[x[1]].get('title') or ''))
    return [paper(pid) for _,pid in hits[:25]]
@app.get('/api/paper/{pid}')
def get_paper(pid: str):
    return paper(pid)
@app.get('/api/connections/{pid}')
def connections(pid: str, scope: Literal['cross','all']='cross', mode: Literal['abstract','balanced','mechanism']='abstract'):
    source = paper(pid)
    field = source['field']
    if scope == 'cross' and not field: raise HTTPException(422, 'No field label; choose all fields.')
    i = ix[pid]
    sa, sc = abstract @ abstract[i], canonical @ canonical[i]
    weight = {'abstract':1., 'balanced':.75, 'mechanism':0.}[mode]
    scores = weight*sa + (1-weight)*sc
    eligible = [j for j,p in enumerate(ids) if p != pid and (scope == 'all' or (fields.get(p) and fields[p] != field))]
    eligible.sort(key=lambda j: -float(scores[j]))
    return {'source':source, 'scope':scope, 'mode':mode, 'results':[paper(ids[j]) | {'abstract_similarity':round(float(sa[j]),4), 'mechanism_similarity':round(float(sc[j]),4)} for j in eligible[:20]]}
class Feedback(BaseModel):
    source: str
    target: str
    verdict: Literal['useful','not_useful']
    mode: Literal['abstract','balanced','mechanism']
@app.post('/api/feedback')
def feedback(f: Feedback):
    if f.source not in ix or f.target not in ix or f.source == f.target: raise HTTPException(400,'Invalid pair')
    with (ROOT / 'feedback.jsonl').open('a') as out:
        out.write(json.dumps(f.dict() | {'time':int(time.time())}) + '\n')
    return {'saved':True}
