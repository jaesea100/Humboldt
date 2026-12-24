"""Experimental relevance scoring for a research problem against title/abstract pairs.

The extractors preserve original sentences. An excerpt is evidence for inspection,
not a verified account of a mechanism.
"""
import os
import re
from pathlib import Path
import numpy as np
from representation import BOUNDARY, CUES

REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL = Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
AIM = re.compile(r'\b(?:objectives?|aim(?:s|ed)?|purpose|challenge|problem|unknown|unclear|lack|difficult|need|whether|investigat\w*|examin\w*|seek|sought|goal)\b',re.I)
METHOD = re.compile(r'\b(?:methods?|using|used|use|via|through|based on|applied|designed|measur\w*|approach|algorithm|framework|model(?:led|ed|ing|s)?|simulat\w*|propos\w*|compar\w*|intervention|estimat\w*|experiment\w*|evaluat\w*|randomi[sz]\w*|analy[sz]\w*|develop\w*)\b',re.I)
WORDS = re.compile(r'[a-z]{4,}')
STOP = set('from this with that have were their using used based through between than these those when which where whether into study results data paper method methods research how could would what also been such more other'.split())


def facets(abstract):
    sentences = [s.strip() for s in BOUNDARY.split(abstract.strip()) if s.strip()]
    if not sentences:
        raise ValueError('Missing abstract')
    aim = next((s for s in sentences if AIM.search(s)),sentences[0])
    def strength(i):
        s=sentences[i]
        return (2*bool(METHOD.search(s)) + sum(bool(p.search(s)) for p in CUES.values()),
                s != aim, -i)
    indices = sorted(range(len(sentences)), key=strength, reverse=True)
    selected = sorted(i for i in indices[:2] if strength(i)[0])
    return aim, ' '.join(sentences[i] for i in selected)


def words(text):
    return set(WORDS.findall(text.casefold())) - STOP


def encoder():
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(MODEL),device='cpu',local_files_only=True)


FEATURES = ['title','problem','method','title_overlap','problem_overlap','method_overlap',
            'method_minus_title','method_minus_problem','problem_method_product',
            'title_squared','problem_squared','method_squared']


def features(model, groups):
    # Encode each distinct string once. A missing method uses the problem as a neutral fallback.
    triples=[]
    for question, candidates in groups:
        if not question.strip() or not candidates:
            raise ValueError('A problem and at least one candidate are required')
        for title, abstract in candidates:
            aim, method=facets(abstract)
            triples.append((question,title or aim,aim,method or aim))
    unique=list(dict.fromkeys(s for row in triples for s in row))
    vectors=model.encode(unique,batch_size=24,normalize_embeddings=True,show_progress_bar=False)
    if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError('Invalid facet vectors')
    lookup=dict(zip(unique,vectors))
    out=[]
    for q,t,p,m in triples:
        a,b,c=[float(lookup[q] @ lookup[s]) for s in (t,p,m)]
        qw=words(q)
        overlap=[len(qw & words(s))/max(1,len(qw)) for s in (t,p,m)]
        out.append([a,b,c,*overlap,c-a,c-b,b*c,a*a,b*b,c*c])
    return np.asarray(out)


def fit(x):
    """Each training group consists of the labeled paper followed by distractors."""
    from sklearn.linear_model import LogisticRegression
    if x.ndim!=3 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError('Expected finite grouped features')
    differences=(x[:,0:1,:]-x[:,1:,:]).reshape(-1,x.shape[-1])
    scale=np.maximum(differences.std(axis=0),1e-6)
    pairs=np.vstack((differences,-differences))/scale
    y=np.repeat([1,0],len(differences))
    model=LogisticRegression(C=0.1,fit_intercept=False,max_iter=1000)
    model.fit(pairs,y)
    return model.coef_[0]/scale


def rank_candidates(question, candidates, model, weights):
    """Return scored evidence. No CPR IDs, labels, ordering or strata are used."""
    if len(weights)!=len(FEATURES) or not np.isfinite(weights).all():
        raise ValueError('Invalid weights')
    scored=features(model,[(question,[(r.get('title'),r['abstract']) for r in candidates])]) @ weights
    out=[]
    for row,score in zip(candidates,scored):
        aim,method=facets(row['abstract'])
        out.append(dict(id=row['id'],score=float(score),problem=aim,method=method or None))
    return sorted(out,key=lambda r:(-r['score'],str(r['id'])))
