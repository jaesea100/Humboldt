"""Evidence-based reordering of a fixed shortlist. Matches are hypotheses."""
import re
import numpy as np
from representation import BOUNDARY
from transfer_rank import AIM, METHOD

CONSTRAINT=re.compile(r'\b(?:under|despite|limited|lack(?:s|ing)?|without|while|when|given|assuming|constraint\w*|scarce|small samples?|noisy|incomplete|sparse|few[- ]shot|low[- ]resource|budget|unobserved|only|even if|in the presence of)\b',re.I)
OUTCOME=re.compile(r'\b(?:results?|conclusions?|found|show(?:s|ed|n)?|reveal\w*|evidence|demonstrat\w*|improv\w*|outperform\w*|achiev\w*|decreas\w*|increas\w*|reduc\w*|perform\w*|effect\w*|accurac\w*|outcome\w*|predict\w*|prevent\w*|optimi\w*)\b',re.I)
PROCESS=re.compile(r'\b(?:by|using|through|via|based on|because|leads? to|caus\w*|mediat\w*|driv\w*|induc\w*|enable\w*|trigger\w*|mechanism\w*|explain\w*)\b',re.I)
WEIGHTS={'problem':.25,'method':.4,'constraint':.15,'outcome':.2}


def evidence(text, question=False):
    """Return whole original sentences. Never fill an absent paper method with its title."""
    parts=[p.strip() for p in BOUNDARY.split(text.strip()) if p.strip()]
    if not parts: raise ValueError('No source text')
    def pick(score,late=False):
        j=max(range(len(parts)),key=lambda i:(score(parts[i]),i if late else -i))
        return parts[j] if score(parts[j]) else None
    result=dict(problem=pick(lambda x:bool(AIM.search(x))) or parts[0],
                method=pick(lambda x:2*bool(PROCESS.search(x))+bool(METHOD.search(x))),
                constraint=pick(lambda x:bool(CONSTRAINT.search(x))),
                outcome=pick(lambda x:bool(OUTCOME.search(x)),True))
    if question:
        # A question can specify a goal without proposing a method.
        result['problem']=text.strip()
        result['method']=result['method'] or text.strip()
        result['outcome']=result['outcome'] or text.strip()
    return result


def role_scores(query, candidates, lookup):
    """Missing evidence stays neutral relative to this shortlist."""
    components={}
    for role,weight in WEIGHTS.items():
        q=query[role]
        if not q: continue
        values=np.array([float(lookup[q]@lookup[p[role]]) if p[role] else np.nan
                         for p in candidates])
        ok=np.isfinite(values)
        contribution=np.zeros(len(values))
        if ok.sum()>1:
            v=values[ok]
            contribution[ok]=weight*np.clip((v-v.mean())/max(.05,v.std()),-2,2)
        components[role]=contribution
    return components


def rerank(query, candidates, lookup, ids):
    """Input candidates are already in baseline order. Bound each role's influence."""
    if len(candidates)!=len(ids) or len(set(ids))!=len(ids) or not len(ids):
        raise ValueError('Invalid shortlist')
    pieces=role_scores(query,candidates,lookup)
    # Log-rank prior makes a large jump require stronger evidence.
    score=-np.log1p(np.arange(len(ids))) + .8*sum(pieces.values())
    return np.lexsort((np.asarray(ids),-score)),pieces


def inspect(question, papers, model):
    """Inspect one ordered BGE shortlist, retaining source references for every match."""
    if not 1<=len(papers)<=50: raise ValueError('Expected 1 to 50 candidates')
    q=evidence(question,True)
    docs=[evidence(r['abstract']) for r in papers]
    strings=list(dict.fromkeys(s for p in [q]+docs for s in p.values() if s))
    lookup=dict(zip(strings,model.encode(strings,normalize_embeddings=True,show_progress_bar=False)))
    order,parts=rerank(q,docs,lookup,[r['id'] for r in papers])
    return {'question_evidence':q,'results':[dict(id=papers[i]['id'],baseline_rank=int(i)+1,
            evidence=docs[i],contributions={k:float(v[i]) for k,v in parts.items()}) for i in order]}
