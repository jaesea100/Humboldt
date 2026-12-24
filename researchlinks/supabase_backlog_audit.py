"""Read-only eligibility audit for papers absent from live abstract retrieval."""
import argparse
from collections import Counter
import json
from pathlib import Path

from dotenv import dotenv_values
from supabase_humboldt import SupabaseHumboldt
from supabase_coverage_audit import page_ids, ROOT


def audit(output):
    if output.exists():raise FileExistsError(output)
    env=dotenv_values(ROOT.parent/'Puzzle/.env',interpolate=False)
    store=SupabaseHumboldt(env.get('SUPABASE_URL',''),env.get('SUPABASE_SERVICE_KEY',''))
    papers=page_ids(store,'papers','paper_id,domain')
    pass_ids={name:{row['paper_id'] for row in page_ids(store,name)} for name in ('pass_1','pass_2','pass_3','embeddings')}
    vector_ids={row['paper_id'] for row in page_ids(store,'embeddings',filters={'vector_abstract':'not.is.null'})}
    missing=[row for row in papers if row['paper_id'] not in vector_ids]
    bodies=store._fetch('papers','paper_id,abstract',[row['paper_id'] for row in missing])
    if len(bodies)!=len(missing):raise RuntimeError('Live backlog changed during audit')
    rows=[]
    for paper in missing:
        pid=paper['paper_id'];body=' '.join((bodies[pid]['abstract'] or '').split())
        rows.append({'paper_id':pid,'domain':paper.get('domain'),'normalized_abstract_chars':len(body),
                     'eligible_legacy_100_char_min':len(body)>=100,
                     'has_pass_1':pid in pass_ids['pass_1'],'has_pass_2':pid in pass_ids['pass_2'],
                     'has_pass_3':pid in pass_ids['pass_3'],'has_embedding_row':pid in pass_ids['embeddings']})
    summary=Counter({'missing_vectors':len(rows)})
    for row in rows:
        summary['eligible_abstracts']+=row['eligible_legacy_100_char_min']
        for k in ('has_pass_1','has_pass_2','has_pass_3','has_embedding_row'):summary[k]+=row[k]
    per_domain={}
    for row in rows:
        count=per_domain.setdefault(row['domain'] or 'unknown',Counter());count['missing_vectors']+=1
        count['eligible_abstracts']+=row['eligible_legacy_100_char_min']
    result={'protocol':'Read-only live paper and pipeline membership audit. Eligibility uses legacy embed_abstract.py minimum of 100 '
             'whitespace-normalized characters. Eligibility alone is not a rights audit, an ingestion approval, or proof of relevance. '
             'No embeddings or extracted records were added or changed.','counts':summary,'per_domain':per_domain,'rows':rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({'counts':summary,'per_domain':per_domain},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args();audit(args.output)
