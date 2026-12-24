import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
from fastapi.testclient import TestClient

from app_v2 import create_app
from reranking import RerankDecision
from supabase_humboldt import SupabaseHumboldt, ground_pass1


class Encoder:
    def encode(self,text):
        vector=np.zeros(1024,dtype=np.float32);vector[0]=1;return vector


class Ranker:
    model='fixture/ranker'
    prompt_version='fixture-v1'
    def rerank(self,query,candidates):
        return RerankDecision(tuple(row['id'] for row in reversed(candidates)),self.model,self.prompt_version)


class SupabaseTests(unittest.TestCase):
    def setUp(self):
        self.rows={f'W{i:03d}':{'paper_id':f'W{i:03d}','title':f'Title {i}',
                    'abstract':f'A scientific study {i} describes a specific mechanism for improving research outcomes.',
                    'domain':'same' if i<60 else 'other'} for i in range(120)}
        self.rows['W061']['abstract']=self.rows['W060']['abstract']
        self.rows['W062']['abstract']='Find publisher text from another article.'
        self.calls=[]
        self.vector=Encoder().encode('query')
        def handle(request):
            table=request.url.path.split('/')[-1];params=request.url.params;self.calls.append((request.method,table,dict(params)))
            if table in ('match_papers_abstract','researchlinks_match_papers_abstract'):
                payload=json.loads(request.content);depth=payload['match_count']
                candidates=[{'paper_id':pid,'similarity':1-i/1000} for i,pid in enumerate(self.rows)]
                if table.startswith('researchlinks_'):
                    candidates=[r for r in candidates if self.rows[r['paper_id']]['domain']!=payload['excluded_domain']
                                and r['paper_id'] not in payload['excluded_ids'] and self.rows[r['paper_id']]['abstract']!=payload['excluded_abstract']]
                prefix=candidates[:depth];offset=int(params.get("offset",0));limit=int(params.get("limit",min(depth,1000)))
                return httpx.Response(200,json=prefix[offset:offset+limit])
            if table=='match_papers_lexical':
                return httpx.Response(200,json=[{'paper_id':'W060','similarity':1.0}])
            if table=='embeddings':
                if params.get('select')=='paper_id':return httpx.Response(206,headers={'Content-Range':'0-0/120'},json=[{'paper_id':'W000'}])
                pid=params.get('paper_id','')[4:-1]
                return httpx.Response(200,json=[{'paper_id':pid,'vector_abstract':self.vector.tolist()}])
            if table=='papers' and params.get('select')=='paper_id,domain':
                start=params.get('paper_id','gt.')[3:]
                return httpx.Response(200,json=[{'paper_id':pid,'domain':row['domain']} for pid,row in self.rows.items() if pid>start])
            ids=params.get('paper_id','')[4:-1].split(',')
            if table=='papers':return httpx.Response(200,json=[self.rows[pid] for pid in ids if pid in self.rows])
            if table.startswith('pass_'):
                return httpx.Response(200,json=[{'paper_id':pid,'extractor_model':'fixture','prompt_version':'1','extracted_at':'2026-12-23T00:00:00Z',
                                                      'methods':'Recorded derived method'} for pid in ids if pid!='W064' or table!='pass_3'])
            raise AssertionError(f'Unexpected route {table}')
        self.client=httpx.Client(base_url='https://fixture.example/rest/v1/',transport=httpx.MockTransport(handle))
        self.addCleanup(self.client.close)
        self.store=SupabaseHumboldt('https://fixture.example','fixture',client=self.client)

    def test_cross_field_widens_and_filters_repeated_text(self):
        import re
        result=self.store.search_candidates(self.vector,scope='cross',source_field='same',exclude=['W060'],
            exclude_abstract=self.rows['W060']['abstract'],hide_pattern=re.compile('publisher'),limit=5)
        self.assertEqual([row['paper_id'] for row,_ in result.rows],['W063','W064','W065','W066','W067'])
        self.assertEqual(result.rpc_calls,2)
        self.assertFalse(result.limited)

    def test_legacy_rpc_pages_past_postgrest_cap(self):
        self.rows={f'W{i:05d}':{'paper_id':f'W{i:05d}','title':f'Title {i}',
                   'abstract':f'Scientific mechanism {i} with a distinct technical method.',
                   'domain':'same' if i<1050 else 'other'} for i in range(1100)}
        found=self.store.search_candidates(self.vector,scope='cross',source_field='same',limit=10)
        self.assertEqual([row['paper_id'] for row,_ in found.rows],[f'W{i:05d}' for i in range(1050,1060)])
        self.assertEqual(found.examined,1100)
        self.assertFalse(found.limited)
        self.assertTrue(any(params.get('offset')=='1000' for _,table,params in self.calls if table=='match_papers_abstract'))

    def test_opt_in_filtered_rpc_pushes_scope_and_exclusions(self):
        filtered=SupabaseHumboldt('https://fixture.example','fixture',client=self.client,filtered_rpc=True)
        found=filtered.search_candidates(self.vector,scope='cross',source_field='same',exclude=['W060'],
                                         exclude_abstract=self.rows['W060']['abstract'],limit=5)
        self.assertEqual(found.rpc_calls,1)
        self.assertEqual([row['paper_id'] for row,_ in found.rows],['W062','W063','W064','W065','W066'])
        self.assertTrue(any(table=='researchlinks_match_papers_abstract' for _,table,_ in self.calls))

    def test_pass_grounding_uses_only_exact_source_spans(self):
        abstract="A scientific paper describes a specific mechanism for improving outcomes."
        structured={'passes':{'pass_1':{'record_sha256':'fingerprint','extraction':{
            'grounding_flags':{'role_eligibility':{'source_span':'describes a specific mechanism'}},
            'methods':'fabricated method outside the abstract','results':'improving outcomes'}}}}
        result=ground_pass1(structured,abstract)
        self.assertEqual(result['status'],'exact_source_substring')
        self.assertEqual(len(result['citations']),2)
        for citation in result['citations']:
            self.assertEqual(abstract[citation['char_start']:citation['char_end']],citation['quote'])
        self.assertNotIn('methods',{r['source_field'] for r in result['citations']})
        self.assertEqual(ground_pass1({'passes':{}},abstract)['status'],'pass_1_unavailable')

    def test_pass_provenance_and_missing_data(self):
        extracted=self.store.structured_passes(['W063','W064'])
        self.assertEqual(extracted['W063']['status'],'available')
        self.assertEqual(extracted['W064']['missing'],['pass_3'])
        self.assertEqual(extracted['W064']['status'],'partial')
        value=extracted['W063']['passes']['pass_1']
        digest=hashlib.sha256(json.dumps(value['extraction'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(value['record_sha256'],digest)

    def test_live_explanation_exposes_bound_pass_hashes_and_exact_abstract_quotes(self):
        class Explainer:
            model="fixture"
            prompt_version="fixture-v1"
            def explain(self,problem,source):
                self.source=source
                quote="describes a specific mechanism"
                return {"status":"candidate_hypothesis","source_technique":"Mechanism identification",
                        "proposed_application":"Test the mechanism","assumptions":["Relevance must be established"],
                        "limitations":["No proof of transfer"],"verification_steps":["Check target assumptions"],
                        "citations":[{"quote":quote}],"generation":{"derived_context_included":True}}
        explainer=Explainer()
        api=create_app([],None,{"model":"fixture","revision":"query-only","dimension":1024,"max_seq_length":512},
                       {},{},Encoder(),explainer=explainer,supabase_store=self.store)
        with TestClient(api) as client:
            reply=client.post('/v1/evidence/explain',json={'problem':'Find a useful causal mechanism to test','source_kind':'paper','source_id':'W063'})
            self.assertEqual(reply.status_code,200)
            body=reply.json()
            self.assertEqual(body['scientific_status'],'unverified_hypothesis')
            self.assertIn('pass_1',explainer.source['derived_context'])
            quote=body['hypothesis']['citations'][0]
            self.assertEqual(self.rows['W063']['abstract'][quote['source_char_start']:quote['source_char_end']],quote['quote'])
            binding=body['source_provenance']['derived_context']
            self.assertEqual(binding['scientific_status'],'model_derived_unverified')
            self.assertIn('pass_1',binding['record_hashes'])

    def test_live_api_uses_remote_ids_reranks_and_enriches(self):
        with TemporaryDirectory() as tmp:
            api=create_app([],None,{'model':'fixture','revision':'query-only','dimension':1024,'max_seq_length':512},
                           {},{},Encoder(),Path(tmp)/'feedback.jsonl',reranker=Ranker(),supabase_store=self.store)
            with TestClient(api) as client:
                body=client.post('/v1/discover',json={'problem':'Find a robust mechanism to transfer into my research','scope':'cross',
                                'source_field':'same','ranking':'llm','top_k':3}).json()
                self.assertEqual(body['retrieval']['backend'],'supabase_pgvector')
                self.assertFalse(body['retrieval']['vector_revision_verified'])
                self.assertIsNone(body['retrieval']['revision'])
                self.assertEqual(body['retrieval']['query_encoder_revision'],'query-only')
                self.assertEqual(body['retrieval']['rpc_calls'],2)
                self.assertEqual(body['ranking']['applied'],'llm')
                self.assertEqual([row['id'] for row in body['results']],['W070','W069','W068'])
                self.assertTrue(all('pass_1' in row['structured_passes']['passes'] for row in body['results']))
                self.assertEqual(client.get('/v1/documents/W064').json()['document']['structured_passes']['status'],'partial')
                self.assertEqual(client.get('/v1/models').json()['retrieval']['abstract_embeddings'],120)
                self.assertEqual(client.get('/v1/documents/missing').status_code,404)
                self.assertEqual(client.get('/api/search',params={'q':'W064'}).json()[0]['id'],'W064')
                related=client.get('/api/connections/W000',params={'scope':'cross'}).json()
                self.assertTrue(all(r['field']=='other' and r['id']!='W000' for r in related['results']))
        self.assertTrue(all(method=='GET' or (method=='POST' and table.startswith('match_papers_')) for method,table,_ in self.calls))


if __name__=='__main__':unittest.main()
