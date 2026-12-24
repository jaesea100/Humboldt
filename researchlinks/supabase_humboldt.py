"""Read-only integration with Humboldt's existing Supabase papers and Pass 1–3 schema."""
from dataclasses import dataclass
import hashlib
import json
import math
import re
from urllib.parse import urlsplit
from time import sleep

import httpx
import numpy as np


PAPER_COLUMNS = 'paper_id,title,abstract,domain,doi,year,source,journal,publisher,venue_type,venue_citedness,is_oa,oa_status,oa_url,authors'
EXTRACTION_COLUMNS = {
    'pass_1': 'paper_id,key_entities,methods,results,limitations,context,extractor_model,prompt_version,extracted_at,grounding_flags,reflection_used',
    'pass_2': 'paper_id,system_type,mechanism_types,effect_type,interaction_type,causal_summary,canonical_sentence,constraints,constraints_text,extractor_model,prompt_version,extracted_at',
    'pass_3': 'paper_id,mechanism_family,system_dynamics,structural_principle,domain_neutral_input,domain_neutral_output,canonical_sentence_p3,extractor_model,prompt_version,extracted_at',
}
ID_PATTERN = re.compile(r'[A-Za-z0-9_-]{1,100}')
MAX_RPC_RESULTS = 1000  # PostgREST page limit.
MAX_RPC_SCAN = 10000  # Bounded legacy RPC pagination for selective filters.


@dataclass(frozen=True)
class CandidateSearch:
    rows: list[tuple[dict, float]]
    examined: int
    rpc_calls: int
    exhausted: bool
    limited: bool


class SupabaseHumboldt:
    """Only table reads and the existing stable retrieval RPCs are used."""
    def __init__(self, url: str, api_key: str, *, client=None, filtered_rpc=False):
        parsed = urlsplit(url)
        if parsed.scheme != 'https' or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('Supabase URL must be an HTTPS project URL')
        if client is None:
            if not api_key:
                raise ValueError('Supabase server credential required')
            client = httpx.Client(base_url=url.rstrip('/')+'/rest/v1/',
                                  headers={'apikey':api_key,'Authorization':f'Bearer {api_key}'},
                                  timeout=20,follow_redirects=False,trust_env=False)
        self.client=client
        self.filtered_rpc=filtered_rpc
        self.rpc_name="researchlinks_match_papers_abstract" if filtered_rpc else "match_papers_abstract"

    @staticmethod
    def _id(pid):
        if not isinstance(pid,str) or not ID_PATTERN.fullmatch(pid):
            raise ValueError('Invalid paper identifier')
        return pid

    @staticmethod
    def _rows(response):
        response.raise_for_status()
        rows=response.json()
        if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
            raise RuntimeError('Invalid Supabase response')
        return rows

    def _read_request(self,method,path,**kwargs):
        # Only read-only table GETs or stable retrieval RPCs call this method.
        # A transient gateway/database failure may be replayed without mutations.
        for attempt in range(3):
            try:
                response=self.client.request(method,path,**kwargs)
            except (httpx.TimeoutException,httpx.NetworkError):
                if attempt==2:raise
                sleep(.5*2**attempt)
                continue
            if response.status_code not in (429,500,502,503,504) or attempt==2:
                return self._rows(response)
            delay=.5*2**attempt
            if response.status_code==429:
                try:delay=max(delay,min(5,float(response.headers.get('Retry-After','1'))))
                except ValueError:pass
            sleep(delay)
        raise RuntimeError('Supabase read did not complete')

    def _get(self, table, params):
        return self._read_request('GET',table,params=params)

    def _rpc(self, name, payload, params=None):
        return self._read_request('POST','rpc/'+name,json=payload,params=params)

    def count(self, table, **filters):
        response=self.client.get(table,params={'select':'paper_id','limit':1,**filters},headers={'Prefer':'count=exact'})
        response.raise_for_status()
        value=response.headers.get('content-range','').split('/')[-1]
        if not value.isdigit():raise RuntimeError('Supabase did not supply an exact count')
        return int(value)

    def catalog(self):
        """Collect live field names with stable keyset pagination, never all text or vectors."""
        fields=set();last=None;count=0
        while True:
            params={'select':'paper_id,domain','order':'paper_id.asc','limit':1000}
            if last is not None:params['paper_id']='gt.'+last
            page=self._get('papers',params)
            if not page:break
            ids=[self._id(row['paper_id']) for row in page]
            if ids!=sorted(set(ids)) or (last is not None and ids[0]<=last):
                raise RuntimeError('Supabase paper catalog pagination is inconsistent')
            fields.update(row['domain'] for row in page if row.get('domain'))
            count+=len(page);last=ids[-1]
            if len(page)<1000:break
        return {'papers':count,'abstract_embeddings':self.count('embeddings',vector_abstract='not.is.null'),
                'fields':sorted(fields)}

    def _fetch(self,table,columns,ids):
        ids=list(dict.fromkeys(self._id(pid) for pid in ids))
        output={}
        for start in range(0,len(ids),100):
            batch=ids[start:start+100]
            rows=self._get(table,{'select':columns,'paper_id':'in.('+','.join(batch)+')','limit':len(batch)})
            for row in rows:
                pid=self._id(row.get('paper_id'))
                if pid not in batch or pid in output:raise RuntimeError('Unexpected or duplicate Supabase record')
                output[pid]=row
        return output

    def papers(self,ids):
        return self._fetch('papers',PAPER_COLUMNS,ids)

    def paper(self,pid):
        if not isinstance(pid,str) or not ID_PATTERN.fullmatch(pid):return None
        return self.papers([pid]).get(pid)

    def structured_passes(self,ids):
        ids=list(dict.fromkeys(ids))
        by_id={pid:{'status':'available','scientific_status':'model_derived_unverified','passes':{},'missing':[]} for pid in ids}
        for table,columns in EXTRACTION_COLUMNS.items():
            rows=self._fetch(table,columns,ids)
            for pid in ids:
                if pid not in rows:
                    by_id[pid]['missing'].append(table)
                    continue
                row=rows[pid]
                content={k:v for k,v in row.items() if k!='paper_id'}
                digest=hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
                by_id[pid]['passes'][table]={'source_table':table,'paper_id':pid,'record_sha256':digest,'extraction':content}
        for value in by_id.values():
            if value['missing']:value['status']='partial' if value['passes'] else 'missing'
        return by_id

    @staticmethod
    def _vector(value):
        if isinstance(value,str):value=json.loads(value)
        array=np.asarray(value,dtype=np.float32)
        if array.shape!=(1024,) or not np.isfinite(array).all():raise ValueError('Invalid BGE vector')
        norm=np.linalg.norm(array)
        if not np.isfinite(norm) or norm<=0:raise ValueError('Invalid BGE vector norm')
        return array/norm

    def stored_vector(self,pid):
        rows=self._fetch('embeddings','paper_id,vector_abstract',[pid])
        value=rows.get(pid,{}).get('vector_abstract')
        return self._vector(value) if value is not None else None

    def lexical_search(self,query,limit=25):
        direct=self.paper(query.strip())
        if direct is not None:return [direct]
        rows=self._rpc('match_papers_lexical',{'query_text':query,'match_count':limit})
        ids=[self._id(r['paper_id']) for r in rows];papers=self.papers(ids)
        return [papers[pid] for pid in ids if pid in papers]

    def search_candidates(self,vector,*,scope='all',source_field=None,exclude=(),exclude_abstract=None,hide_pattern=None,limit=20):
        vector=self._vector(vector)
        if scope not in ('all','cross') or (scope=='cross' and not source_field) or not 1<=limit<=100:
            raise ValueError('Invalid retrieval parameters')
        excluded=set(exclude);seen=set();paper_cache={};rpc_calls=0
        def request(depth,params=None):
            nonlocal rpc_calls
            payload={'query_embedding':vector.tolist(),'match_count':depth}
            if self.filtered_rpc:
                payload.update(excluded_domain=source_field if scope=='cross' else None,
                               excluded_ids=sorted(self._id(pid) for pid in excluded),excluded_abstract=exclude_abstract)
            rows=self._rpc(self.rpc_name,payload,params=params)
            rpc_calls+=1
            maximum=min(depth,MAX_RPC_RESULTS)
            if len(rows)>maximum:raise RuntimeError('Supabase returned too many candidates')
            scored=[];batch_ids=set()
            for row in rows:
                pid=self._id(row['paper_id']);score=row['similarity']
                if pid in batch_ids or not isinstance(score,(float,int)) or not math.isfinite(score):
                    raise RuntimeError('Invalid Supabase candidate')
                batch_ids.add(pid);scored.append((pid,float(score)))
            scored.sort(key=lambda item:(-item[1],item[0]))
            return scored

        def accept(scored):
            # Rank and deduplicate the complete retrieved prefix; on a widening
            # call the first prefix may differ at its boundary due to ties.
            accepted=[];abstracts=set()
            new_ids=[pid for pid,_ in scored if pid not in seen and pid not in excluded]
            paper_cache.update(self.papers(new_ids));seen.update(new_ids)
            for pid,score in scored:
                paper=paper_cache.get(pid)
                if pid in excluded or paper is None:continue
                field=paper.get('domain');text=(paper.get('abstract') or '').strip()
                if scope=='cross' and (not field or field==source_field):continue
                if not text or text==exclude_abstract or text in abstracts or (hide_pattern and hide_pattern.search(text)):continue
                abstracts.add(text);accepted.append((paper,score))
                if len(accepted)==limit:break
            return accepted

        depth=min(MAX_RPC_RESULTS,max(50,limit*4))
        while True:
            scored=request(depth)
            accepted=accept(scored)
            exhausted=len(scored)<depth
            if len(accepted)>=limit or exhausted:
                return CandidateSearch(accepted,len(scored),rpc_calls,exhausted,False)
            if depth==MAX_RPC_RESULTS:break
            depth=min(MAX_RPC_RESULTS,depth*2)
        if self.filtered_rpc:
            return CandidateSearch(accepted,len(scored),rpc_calls,False,True)

        # The legacy RPC accepts a larger match_count than one PostgREST page.
        # Use one fixed ordered result window and fetch its pages until enough
        # eligible candidates are available. The migration-backed RPC needs no
        # such broad scan for domain filters.
        ordered=[];page_ids=set()
        for offset in range(0,MAX_RPC_SCAN,MAX_RPC_RESULTS):
            page=request(MAX_RPC_SCAN,{'order':'similarity.desc,paper_id.asc','offset':offset,'limit':MAX_RPC_RESULTS})
            if any(pid in page_ids for pid,_ in page):raise RuntimeError('Supabase ranked pages overlap')
            if ordered and page and (-page[0][1],page[0][0])<(-ordered[-1][1],ordered[-1][0]):
                raise RuntimeError('Supabase ranked pages are out of order')
            ordered.extend(page);page_ids.update(pid for pid,_ in page)
            accepted=accept(ordered)
            exhausted=len(page)<MAX_RPC_RESULTS
            if len(accepted)>=limit or exhausted:
                return CandidateSearch(accepted,len(ordered),rpc_calls,exhausted,False)
        return CandidateSearch(accepted,len(ordered),rpc_calls,False,len(accepted)<limit)


def ground_pass1(structured, abstract):
    """Expose only mechanically verified, contiguous source text for stored Pass 1."""
    entry=structured.get('passes',{}).get('pass_1')
    if not entry:
        return {'status':'pass_1_unavailable','citations':[]}
    extraction=entry['extraction']
    flags=extraction.get('grounding_flags') or {}
    roles=flags.get('role_eligibility') or {} if isinstance(flags,dict) else {}
    span=roles.get('source_span') if isinstance(roles,dict) else None
    proposed=[('reported_finding_span',span),('results',extraction.get('results')),('methods',extraction.get('methods'))]
    citations=[];seen=set()
    for field,quote in proposed:
        if not isinstance(quote,str) or len(quote.strip())<12 or quote in seen:continue
        start=abstract.find(quote)
        if start<0:continue
        seen.add(quote)
        citations.append({'source_field':field,'quote':quote,'char_start':start,'char_end':start+len(quote)})
    return {'status':'exact_source_substring' if citations else 'no_exact_stored_span',
            'scientific_status':'source_span_verified_extraction_unverified','pass_1_record_sha256':entry['record_sha256'],
            'citations':citations}
