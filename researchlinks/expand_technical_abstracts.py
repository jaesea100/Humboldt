"""Stage licensed mathematics and CS abstract sources beside the full-text index."""
from dataclasses import asdict
import collections
import argparse
import json
from pathlib import Path
import time
import httpx
from donor_expansion import settings,abstract_from,doi_norm
from document_units import Document,Unit,digest,unit_id,serialize,validate_units
from fresh_index import digest_file

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'data/math/arxiv/frontier_v1'
OUT=ROOT/'data/math/technical_expansion_v1'
GROUPS={
 'math.combinatorics':(26,'combinatorics graph theory extremal combinatorial designs'),
 'math.algebra':(26,'algebra finite fields groups rings polynomials'),
 'math.number_theory':(26,'number theory additive combinatorics arithmetic'),
 'math.optimization':(26,'mathematical programming combinatorial optimization'),
 'math.probability':(26,'probability stochastic process random matrices'),
 'math.analysis':(26,'functional analysis differential equations geometry'),
 'math.numerical':(26,'numerical analysis numerical linear algebra approximation'),
 'cs.algorithms':(17,'algorithm design analysis combinatorial algorithms'),
 'cs.complexity':(17,'computational complexity parameterized algorithms'),
 'cs.formal':(17,'formal verification automata logic model checking'),
 'cs.coding':(17,'coding theory error correcting codes information theory'),
 'cs.networks':(17,'graph algorithms network optimization routing'),
 'cs.systems':(17,'distributed algorithms synchronization consensus'),
 'cs.learning':(17,'machine learning optimization generalization algorithms'),
}
PER_GROUP=24
FOCUSED={
 'math.combinatorics.difference_sets':(26,'cyclic difference sets'),
 'math.combinatorics.rulers':(26,'Golomb rulers Sidon sequences'),
 'math.combinatorics.designs':(26,'combinatorial block designs finite geometry'),
 'math.combinatorics.coloring':(26,'Ramsey theory Schur numbers coloring'),
 'math.combinatorics.determinants':(26,'maximal determinant Hadamard matrices'),
 'math.algebra.finite_fields':(26,'finite field primitive irreducible polynomials'),
 'math.algebra.coding':(26,'binary linear BCH error correcting codes'),
 'math.optimization.integer':(26,'integer programming branch and bound combinatorial optimization'),
 'math.optimization.scheduling':(26,'resource constrained scheduling optimization'),
 'math.probability.markov':(26,'Markov chain hitting times coupling'),
 'math.number_theory.modular':(26,'modular arithmetic additive number theory'),
 'math.combinatorics.graphs':(26,'graph bandwidth graph layout pathwidth'),
 'cs.algorithms.sorting':(17,'sorting networks comparator networks'),
 'cs.algorithms.strings':(17,'shortest common supersequence string algorithms'),
 'cs.formal.automata':(17,'synchronizing automata reset words'),
 'cs.formal.verification':(17,'formal verification SAT SMT model checking'),
 'cs.algorithms.debruijn':(17,'de Bruijn sequences graph algorithms'),
 'cs.algorithms.graphs':(17,'graph pathwidth treewidth bandwidth algorithms'),
 'cs.coding.codes':(17,'binary linear BCH Reed Solomon codes'),
 'cs.systems.scheduling':(17,'precedence constrained multiprocessor scheduling'),
 'cs.complexity.exact':(17,'exact exponential algorithms parameterized complexity'),
 'cs.algorithms.matching':(17,'matching network flows combinatorial algorithms'),
 'cs.algorithms.optimization':(17,'constraint satisfaction branch bound optimization'),
 'cs.networks.robust':(17,'fault tolerant distributed graph algorithms'),
}


def dump(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--focused",action="store_true");args=parser.parse_args()
    global OUT,GROUPS,PER_GROUP
    previous=OUT if args.focused else OLD
    if args.focused:
        OUT=ROOT/"data/math/technical_focused_v2";GROUPS=FOCUSED;PER_GROUP=16
    OUT.mkdir(parents=True,exist_ok=True);raw=OUT/'raw';raw.mkdir(exist_ok=True)
    plan={'groups':GROUPS,'per_group':PER_GROUP,'protocol':'Broad mathematics and CS subject coverage selected after the initial eight development-task failures, before a new solving holdout. OpenAlex search, field IDs 26 and 17; 2000–2025 articles, abstract available, not retracted, explicit CC-BY publishedVersion best OA location. Retain up to 24 per group by API relevance order; exclude duplicate IDs, DOIs and text. Reconstructed OpenAlex abstracts, source hashes and attribution; no full-text claim. Existing licensed TeX corpus retained. No provider calls.'}
    if (OUT/'plan.json').exists():
        if json.loads((OUT/'plan.json').read_text())!=json.loads(json.dumps(plan)):raise RuntimeError('Acquisition plan changed')
    else:dump(OUT/'plan.json',plan)
    dst=OUT/'combined.units.jsonl';records=OUT/'abstract_sources.jsonl';receipt=OUT/'acquisition.json'
    if any(p.exists() for p in (dst,records,receipt)):raise FileExistsError('Existing expansion output')
    key=settings().get('OPENALEX_API_KEY')
    if not key:raise RuntimeError('Missing OpenAlex credential')
    prior_units=(previous/('combined.units.jsonl' if args.focused else 'frontier_complete.units.jsonl')).read_text();ids=set();dois=set();texts=set();rows=[];counts={};rejected=collections.Counter()
    if args.focused:
        for row in map(json.loads,(previous/'abstract_sources.jsonl').read_text().splitlines()):
            ids.add(row['document']['document_id'].split(':')[-1]);dois.add(doi_norm(row['doi']));texts.add(row['document']['source_sha256'])
    with httpx.Client(timeout=45,follow_redirects=False) as client:
        for group,(field,query) in GROUPS.items():
            path=raw/(group+'.json');works=[]
            if path.exists():works=json.loads(path.read_text())
            else:
                for page in range(1,3):
                    response=client.get('https://api.openalex.org/works',params={'api_key':key,'filter':f'primary_topic.field.id:{field},from_publication_date:2000-01-01,to_publication_date:2025-12-31,has_abstract:true,best_oa_location.license:cc-by,type:article,is_retracted:false','search':query,'per_page':100,'page':page,'select':'id,doi,title,publication_year,abstract_inverted_index,primary_topic,best_oa_location,authorships,is_retracted'})
                    if response.status_code!=200:raise RuntimeError(f'OpenAlex {response.status_code} for {group}')
                    works.extend(response.json()['results']);time.sleep(.1)
                dump(path,works)
            accepted=0
            for w in works:
                pid=w['id'].rsplit('/',1)[-1];doi=doi_norm(w.get('doi'));loc=w.get('best_oa_location') or {};topic=w.get('primary_topic') or {};actual=(topic.get('field') or {}).get('id','').rsplit('/',1)[-1];abstract=abstract_from(w.get('abstract_inverted_index'));title=w.get('title');authors=[a['author']['display_name'] for a in w.get('authorships',[]) if (a.get('author') or {}).get('display_name')]
                if loc.get('license')!='cc-by' or loc.get('version')!='publishedVersion' or actual!=str(field) or not doi or w.get('is_retracted'):rejected['license_or_field']+=1;continue
                if not abstract or not 100<=len(abstract)<=12000 or not title or not authors:rejected['incomplete_source']+=1;continue
                sha=digest(abstract)
                if pid in ids or doi in dois or sha in texts:rejected['duplicate']+=1;continue
                doc=Document('openalex:'+pid,title,tuple(authors),'https://openalex.org/'+pid,'CC-BY','publishedVersion',group,sha,format='abstract')
                unit=Unit(unit_id(doc,'section',0,len(abstract)),doc.document_id,doc.version,'section','Abstract',abstract,0,len(abstract),0,None,sha)
                validate_units(doc,abstract,[unit]);rows.append({'source':abstract,'document':asdict(doc),'doi':w['doi'],'license_basis':'OpenAlex best_oa_location publishedVersion','license_location':loc,'unit':asdict(unit),'unit_record':serialize(doc,[unit])});ids.add(pid);dois.add(doi);texts.add(sha);accepted+=1
                if accepted==PER_GROUP:break
            counts[group]=accepted;print(group,accepted,flush=True)
    with records.open('x') as f:
        for row in rows:f.write(json.dumps({k:v for k,v in row.items() if k!='unit_record'},ensure_ascii=False)+'\n')
    with dst.open('x') as f:
        f.write(prior_units.rstrip()+'\n')
        for row in rows:f.write(json.dumps(row['unit_record'],ensure_ascii=False)+'\n')
    dump(receipt,{'count':len(rows),'groups':counts,'rejections':rejected,'plan_sha256':digest_file(OUT/'plan.json'),'source_sha256':digest_file(records),'combined_units_sha256':digest_file(dst)})

if __name__=='__main__':main()
