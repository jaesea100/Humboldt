"""Exploratory fold1-dev only: rank supplied CSFCube method pools, not corpus retrieval."""
import json, math, sys
from pathlib import Path
from statistics import mean
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(Path(__file__).parent))
from representation import evidence_pass
root = Path(__file__).parent / 'data' / 'CSFCube'
splits = json.loads((root / 'evaluation_splits.json').read_text())['method']
dev = [x.rsplit('_', 1)[0] for x in splits['fold1_dev']]
reserved = [x.rsplit('_', 1)[0] for x in splits['fold1_test']]
assert not set(dev) & set(reserved)
anns = json.loads((root / 'test-pid2anns-csfcube-method.json').read_text())
docs = {d['paper_id']: d for d in map(json.loads, (root / 'abstracts-csfcube-preds.jsonl').read_text().splitlines())}
ids = sorted(set(dev) | {p for q in dev for p in anns[q]['cands']})
assert all(p in docs for p in ids)
full, cue, method = [], [], []
fallbacks = {'cue': 0, 'method': 0}
for p in ids:
    d = docs[p]
    sentences = d['abstract']
    assert isinstance(sentences, list)
    abstract = ' '.join(sentences)
    full.append(abstract)
    spans = evidence_pass(abstract)['evidence']
    c = ' '.join(x['text'] for x in spans)
    if not c:
        fallbacks['cue'] += 1
        c = abstract
    cue.append(c)
    labels = d.get('pred_labels', [])
    m = ' '.join(s for s, label in zip(sentences, labels) if label == 'method_label') if len(labels) == len(sentences) else ''
    if not m:
        fallbacks['method'] += 1
        m = abstract
    method.append(m)
import os, numpy as np, torch
from sentence_transformers import SentenceTransformer
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
assert torch.backends.mps.is_available(), 'MPS unavailable; no silent fallback'
model = SentenceTransformer('BAAI/bge-large-en-v1.5', device='mps', local_files_only=True)
vectors = {name:model.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=True) for name,texts in [('full',full),('cue',cue)]}
for v in vectors.values():
    assert v.shape == (len(ids), 1024) and np.isfinite(v).all() and np.all(np.linalg.norm(v,axis=1) > 0.99)
index = {p:i for i,p in enumerate(ids)}
def metrics(grades, scores, cands):
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i]))
    gain = lambda g: 2 ** g - 1
    ideal = sorted(grades, reverse=True)
    def dcg(xs):
        return sum(gain(g) / math.log2(i+2) for i,g in enumerate(xs[:20]))
    den = dcg(ideal)
    return {'ndcg20': dcg([grades[i] for i in order]) / den if den else None,
            'p10_ge2': sum(grades[i] >= 2 for i in order[:10]) / 10}
rows = []
for q in dev:
    pool = anns[q]
    cands, grades = pool['cands'], pool['relevance_adju']
    assert len(cands) == len(grades) and all(g in (0,1,2,3) for g in grades)
    row = {'query': q, 'pool_size': len(cands), 'positive_ge2': sum(g >= 2 for g in grades)}
    for name, v in vectors.items():
        scores = v[index[q]] @ v[[index[p] for p in cands]].T
        row[name] = metrics(grades, scores, cands)
    rows.append(row)
summary = {name:{metric:mean(r[name][metric] for r in rows if r[name][metric] is not None) for metric in ('ndcg20','p10_ge2')} for name in vectors}
result = {'scope':'CSFCube method fold1-dev only; supplied judged pools; BGE-large-en-v1.5 MPS freshly encoded, not live snapshot or cross-field proof', 'queries':len(dev), 'reserved_test_queries':len(reserved), 'unique_docs':len(ids), 'fallbacks':fallbacks, 'summary':summary, 'rows':rows}
(root / 'bge_fold1_dev_results.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
