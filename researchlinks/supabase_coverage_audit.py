"""Read-only coverage and sampled legacy embedding compatibility audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dotenv import dotenv_values

from embed_query import QueryEncoder
from supabase_humboldt import SupabaseHumboldt

ROOT=Path(__file__).resolve().parent


def page_ids(store,table,columns='paper_id',filters=None):
    previous=None;rows=[]
    while True:
        params={'select':columns,'order':'paper_id.asc','limit':1000,**(filters or {})}
        if previous is not None:params['paper_id']='gt.'+previous
        values=store._get(table,params)
        if not values:break
        ids=[store._id(r['paper_id']) for r in values]
        if ids!=sorted(set(ids)) or (previous is not None and ids[0]<=previous):raise RuntimeError('Unexpected page order')
        rows.extend(values);previous=ids[-1]
        if len(values)<1000:break
    return rows


def audit(output, samples=48):
    if output.exists():raise FileExistsError(output)
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False)
    store=SupabaseHumboldt(env.get('SUPABASE_URL',''),env.get('SUPABASE_SERVICE_KEY',''))
    papers=page_ids(store,'papers','paper_id,domain')
    abstract_ids={row['paper_id'] for row in page_ids(store,'papers',filters={'abstract':'not.is.null'})}
    sets={table:{r['paper_id'] for r in page_ids(store,table)} for table in ('pass_1','pass_2','pass_3','embeddings')}
    sets['vector_abstract']={r['paper_id'] for r in page_ids(store,'embeddings',filters={'vector_abstract':'not.is.null'})}
    paper_ids={r['paper_id'] for r in papers}
    if any(not values<=paper_ids for values in sets.values()) or not abstract_ids<=paper_ids:
        raise RuntimeError('Orphan rows observed in live snapshot')
    per_domain={}
    for row in papers:
        domain=row['domain'] or 'unknown';pid=row['paper_id']
        counts=per_domain.setdefault(domain,Counter());counts['papers']+=1
        counts['non_null_abstracts']+=int(pid in abstract_ids)
        for table,ids in sets.items():counts[table]+=int(pid in ids)
        counts['non_null_abstract_without_vector']+=int(pid in abstract_ids and pid not in sets['vector_abstract'])
    counts={'papers':len(papers),'non_null_abstracts':len(abstract_ids),**{k:len(v) for k,v in sets.items()},
            'non_null_abstract_without_vector':len(abstract_ids-sets['vector_abstract'])}
    print(json.dumps(counts),flush=True)
    chosen=sorted(sets['vector_abstract'],key=lambda pid:hashlib.sha256(('supabase-vector-parity-v1:'+pid).encode()).hexdigest())[:samples]
    if len(chosen)!=samples:raise RuntimeError('Insufficient embedded papers for sample')
    selected=store.papers(chosen);stored=store._fetch('embeddings','paper_id,vector_abstract',chosen)
    if set(selected)!=set(chosen) or set(stored)!=set(chosen):raise RuntimeError('Live sample changed')
    text=[' '.join((selected[pid]['abstract'] or '').split()) for pid in chosen]
    if any(not t for t in text):raise RuntimeError('Stored vector has no usable abstract')
    meta=json.loads((ROOT/'data/bge_encoder_manifest.json').read_text());encoder=QueryEncoder(meta);encoder._load()
    tokenizer=encoder.model.tokenizer
    lengths=[len(tokenizer.encode(t,truncation=False,verbose=False)) for t in text]
    embeddings=encoder.model.encode(text,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
    rows=[]
    for i,pid in enumerate(chosen):
        previous=store._vector(stored[pid]['vector_abstract']);similarity=float(previous@embeddings[i])
        rows.append({'paper_id':pid,'domain':selected[pid]['domain'],'cosine':similarity,'tokens':lengths[i],
                     'exceeds_legacy_token_limit':lengths[i]>meta['max_seq_length']})
    summary={'count':len(rows),'mean_cosine':float(np.mean([r['cosine'] for r in rows])),
             'min_cosine':min(r['cosine'] for r in rows),'at_least_0_999':sum(r['cosine']>=.999 for r in rows),
             'at_least_0_99':sum(r['cosine']>=.99 for r in rows),'token_limit_exceeded':sum(r['exceeds_legacy_token_limit'] for r in rows)}
    result={'protocol':'Read-only table membership counts, non-null abstract coverage, domain breakdown. Compatibility sample selected by '
             'fixed SHA256 ordering from all live non-null stored abstract vector IDs. Re-embed the whitespace-normalized current abstract '
             'using the pinned BGE encoder and legacy truncation behavior. This is sampled current-content compatibility, not an '
             'historical fingerprint for every database vector or relevance evaluation. Live data may change between pages.',
            'counts':counts,'domains':per_domain,'query_encoder_revision':meta['revision'],'sample_summary':summary,'rows':rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--samples',type=int,default=48);args=parser.parse_args()
    audit(args.output,args.samples)
