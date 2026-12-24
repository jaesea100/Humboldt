import hashlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from app_v2 import DiscoveryRequest, create_app
from reranking import RerankDecision
from discovery_jobs import JobStore, run_once
from operations import QuotaStore

class FakeEncoder:
    def __init__(self): self.calls = 0
    def encode(self, text):
        self.calls += 1
        return np.array([1, 0], dtype=np.float32)

class FakeReranker:
    model="test/reranker"
    prompt_version="transfer-v1"
    def rerank(self, query, candidates):
        return RerankDecision(tuple(row["id"] for row in reversed(candidates)),"test/reranker")

class BrokenReranker:
    def rerank(self, query, candidates):
        raise TimeoutError("provider unavailable")

class FakeRetrievalBackend:
    def __init__(self):self.calls=[]
    def query(self,vector,scope,source_field,excluded,limit):
        self.calls.append((scope,source_field,tuple(excluded),limit))
        return [("c",.99),("b",.88)]

class FakeMathIndex:
    ids=["p0","p1"]
    metadata={"unit_schema":1}
    @property
    def passages(self):return [row for row,_ in self.query(None,2,[])]
    def query(self,vector,limit,kinds,fields=()):
        rows=[]
        for i,kind in enumerate(("theorem","proof")):
            rows.append(({"passage_id":f"p{i}","unit_id":f"u{i}","document_id":"math-doc",
                "document_version":"v1","document_field":"math.LO","document_title":"Transfer theorem","document_authors":["A. Author"],"kind":kind,
                "heading":None,"text":f"Evidence {i}","unit_char_start":0,"unit_char_end":10,
                "source_char_start":100+i*10,"source_char_end":110+i*10,"token_count":4,
                "source_sha256":"hash","source_url":"https://example.org/math","license":"CC-BY"},
                .9-i*.1))
        return rows[:limit]

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "feedback.jsonl"
        self.ids = ["a", "b", "c"]
        self.a = "Alpha study describes a process that changes the outcome."
        self.corpus = {"a": {"title": "Alpha", "abstract": self.a}, "b": {"title": "Beta", "abstract": "Beta study examines a related process and a different outcome."}, "c": {"title": "Gamma", "abstract": "Gamma study examines another process and related outcome."}}
        self.fields = {"a": "X", "b": "Y", "c": "X"}
        self.encoder = FakeEncoder()
        app = create_app(self.ids, np.array([[1,0], [.8,.6], [.6,.8]], dtype=np.float32), {"model":"test", "max_seq_length":512}, self.corpus, self.fields, self.encoder, self.path)
        self.client = TestClient(app)
    def test_search_and_cross_field(self):
        self.assertEqual(self.client.get("/api/search", params={"q":"Alpha"}).json()[0]["id"], "a")
        data = self.client.get("/api/connections/a", params={"scope":"cross"}).json()
        self.assertEqual([x["id"] for x in data["results"]], ["b"])
    def test_abstract_exact_exclusion_and_validation(self):
        data = self.client.post("/api/abstract", json={"abstract":self.a}).json()
        self.assertEqual(data["excluded_exact"], 1)
        self.assertEqual([x["id"] for x in data["results"]], ["b", "c"])
        bad = self.client.post("/api/abstract", json={"abstract":self.a, "scope":"cross"})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(self.encoder.calls, 1)
    def test_publisher_text_filter(self):
        self.corpus["b"]["abstract"] = "Search for other works by this author on this site."
        app = create_app(self.ids, np.array([[1, 0], [.8, .6], [.6, .8]], dtype=np.float32), {"model": "test", "max_seq_length": 512},
                         self.corpus, self.fields, self.encoder, self.path)
        client = TestClient(app)
        self.assertTrue(client.get("/api/paper/b").json()["publisher_text"])
        self.assertEqual(client.get("/api/connections/a").json()["results"][0]["id"], "b")
        filtered = client.get("/api/connections/a?hide_publisher_text=true").json()
        self.assertEqual(filtered["results"], [])
        self.assertEqual(filtered["excluded_exact"], 0)
        pasted = client.post("/api/abstract", json={"abstract": self.a, "hide_publisher_text": True}).json()
        self.assertEqual([x["id"] for x in pasted["results"]], ["c"])

    def test_feedback_only_valid_pair(self):
        self.assertEqual(self.client.post("/api/feedback", json={"source":"a", "target":"a", "verdict":"useful"}).status_code, 400)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.client.post("/api/feedback", json={"source":"a", "target":"b", "verdict":"useful"}).status_code, 200)
        self.assertEqual(json.loads(self.path.read_text())["target"], "b")

    def test_opt_in_llm_reranking_preserves_retrieval_provenance(self):
        app = create_app(self.ids, np.array([[1,0], [.8,.6], [.6,.8]], dtype=np.float32),
                         {"model":"test", "max_seq_length":512}, self.corpus, self.fields,
                         self.encoder, self.path, reranker=FakeReranker(), rerank_depth=2)
        data=TestClient(app).post("/api/abstract",json={"abstract":self.a,"ranking":"llm"}).json()
        self.assertEqual([row["id"] for row in data["results"]],["c","b"])
        self.assertEqual([row["retrieval_rank"] for row in data["results"]],[2,1])
        self.assertEqual([row["final_rank"] for row in data["results"]],[1,2])
        self.assertEqual(data["ranking"]["applied"],"llm")
        self.assertEqual(data["ranking"]["model"],"test/reranker")

    def test_reranking_failure_is_explicit_bge_fallback(self):
        app = create_app(self.ids, np.array([[1,0], [.8,.6], [.6,.8]], dtype=np.float32),
                         {"model":"test", "max_seq_length":512}, self.corpus, self.fields,
                         self.encoder, self.path, reranker=BrokenReranker(), rerank_depth=2)
        data=TestClient(app).post("/api/abstract",json={"abstract":self.a,"ranking":"llm"}).json()
        self.assertEqual([row["id"] for row in data["results"]],["b","c"])
        self.assertEqual(data["ranking"]["applied"],"embedding")
        self.assertEqual(data["ranking"]["status"],"fallback")
        self.assertEqual(data["ranking"]["error"],"TimeoutError")

    def test_unfunded_provider_falls_back_with_explicit_status(self):
        from deepseek_transport import DeepSeekRejected
        class Unfunded:
            def rerank(self,query,candidates):raise DeepSeekRejected(402,"insufficient_balance",60)
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,self.encoder,self.path,
                       reranker=Unfunded(),rerank_depth=2)
        body=TestClient(app).post('/v1/discover',json={'problem':'Find an analogous scientific mechanism','ranking':'llm','top_k':2}).json()
        self.assertEqual(body['ranking']['status'],'fallback')
        self.assertEqual(body['ranking']['applied'],'embedding')
        self.assertEqual(body['ranking']['provider_status'],402)
        self.assertEqual(body['ranking']['provider_error'],'insufficient_balance')
        self.assertEqual([r['id'] for r in body['results']],['a','b'])

    def test_versioned_discovery_accepts_problem_constraints_and_top_k(self):
        app = create_app(self.ids, np.array([[1,0], [.8,.6], [.6,.8]], dtype=np.float32),
                         {"model":"test", "max_seq_length":512}, self.corpus, self.fields,
                         self.encoder, self.path, reranker=FakeReranker(), rerank_depth=2)
        data=TestClient(app).post("/v1/discover",json={
            "problem":"Find a robust method for this research problem",
            "constraints":["must work with sparse data","  "],
            "failed_approaches":["linear approximation"],"ranking":"llm","top_k":2
        }).json()
        self.assertEqual(data["schema_version"],"2026-12-22")
        self.assertEqual(data["query"]["constraints"],["must work with sparse data"])
        self.assertEqual([row["id"] for row in data["results"]],["b","a"])
        self.assertEqual(data["ranking"]["candidate_depth"],2)

    def test_wide_scientific_cascade_and_atomic_fallback(self):
        ids=[f"p{i:02d}" for i in range(50)]
        vectors=np.tile(np.array([1,0],dtype=np.float32),(50,1))
        corpus={pid:{"title":pid,"abstract":f"A distinct study for {pid} describing a technical approach to scientific discovery."} for pid in ids}
        fields={pid:"X" for pid in ids}
        class CountingReranker(FakeReranker):
            def __init__(self,fail=False):self.sizes=[];self.fail=fail
            def rerank(self,query,candidates):
                self.sizes.append(len(candidates))
                if self.fail and len(self.sizes)==2:raise TimeoutError("unavailable")
                return super().rerank(query,candidates)
        for fail in (False,True):
            delegate=CountingReranker(fail)
            app=create_app(ids,vectors,{"model":"test","max_seq_length":512},corpus,fields,self.encoder,
                           self.path,reranker=delegate,scientific_rerank_depth=50)
            client=TestClient(app)
            response=client.post("/v1/discover",json={"problem":"Find a transferable scientific technique","top_k":5,"ranking":"llm"})
            self.assertEqual(response.status_code,200)
            body=response.json()
            self.assertEqual(body["ranking"]["candidate_depth"],50)
            self.assertEqual(client.get("/v1/models").json()["reranking"]["strategy"],"cascade10x4-v1")
            if fail:
                self.assertEqual([row["id"] for row in body["results"]],ids[:5])
                self.assertEqual(body["ranking"]["status"],"fallback")
                self.assertEqual(body["ranking"]["completed_stages"],1)
                self.assertFalse(body["ranking"]["usage_complete"])
            else:
                self.assertEqual(delegate.sizes,[10,10,10,10,10,20])
                self.assertEqual(body["ranking"]["stage_count"],6)
                self.assertEqual(body["ranking"]["applied"],"llm")
                self.assertEqual(body["results"][0]["id"],"p49")
                self.assertEqual(body["results"][0]["retrieval_rank"],50)

    def test_frontier_route_reuses_encoder_and_returns_donors_and_technical_evidence(self):
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,{"a":"ai_ml","b":"biology","c":"chemistry"},
                       self.encoder,self.path,math_index=FakeMathIndex(),reranker=FakeReranker(),rerank_depth=2)
        with TestClient(app) as client:
            before=self.encoder.calls
            body=client.post('/v1/research/discover',json={'problem':'Find technical analogies for a proof problem',
                             'target_discipline':'computer_science','ranking':'embedding','top_k':2,'donor_top_k':2}).json()
            self.assertEqual(self.encoder.calls-before,1)
            self.assertEqual(body['target_discipline'],'computer_science')
            self.assertEqual(body['scientific_donors']['excluded_corpus_field'],'ai_ml')
            self.assertEqual({r['field'] for r in body['scientific_donors']['results']},{'biology','chemistry'})
            self.assertEqual(len(body['technical_passages']['results']),2)
            self.assertEqual(body['technical_fields'],['math.*','cs.*'])
            before=self.encoder.calls
            reranked=client.post('/v1/research/discover',json={'problem':'Find technical analogies for a proof problem',
                                 'target_discipline':'computer_science','ranking':'llm','top_k':2,'donor_top_k':2}).json()
            self.assertEqual(self.encoder.calls-before,1)
            self.assertEqual(reranked['scientific_donors']['ranking']['applied'],'llm')
            self.assertEqual(reranked['technical_passages']['ranking']['applied'],'llm')
            self.assertEqual([row['retrieval_rank'] for row in reranked['technical_passages']['results']],[2,1])

    def test_top_one_still_reranks_full_candidate_depth(self):
        app = create_app(self.ids, np.array([[1,0], [.8,.6], [.6,.8]], dtype=np.float32),
                         {"model":"test", "max_seq_length":512}, self.corpus, self.fields,
                         self.encoder, self.path, reranker=FakeReranker(), rerank_depth=2,
                         math_index=FakeMathIndex())
        client = TestClient(app)
        for route, key, expected in (("/v1/discover", "id", "b"),
                                     ("/v1/math/discover", "passage_id", "p1")):
            result = client.post(route, json={"problem":"Find a robust proof technique", "top_k":1,
                                              "ranking":"llm"}).json()
            self.assertEqual(len(result["results"]), 1)
            self.assertEqual(result["results"][0][key], expected)
            self.assertEqual(result["results"][0]["retrieval_rank"], 2)
            self.assertEqual(result["ranking"]["candidate_depth"], 2)
            self.assertEqual(result["ranking"]["applied"], "llm")

    def test_versioned_evidence_lookup_and_legacy_routes_enforce_auth(self):
        digest=hashlib.sha256(b"test-secret").hexdigest()
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512,"source_sha256":"snapshot"},
                       self.corpus,self.fields,self.encoder,self.path,math_index=FakeMathIndex(),
                       api_key_hashes=[digest])
        client=TestClient(app)
        self.assertEqual(client.get("/v1/documents/a").status_code,401)
        self.assertEqual(client.get("/api/connections/a").status_code,401)
        self.assertEqual(client.post("/api/abstract",json={"abstract":self.a}).status_code,401)
        headers={"Authorization":"Bearer test-secret"}
        paper=client.get("/v1/documents/a",headers=headers).json()
        self.assertEqual(paper["provenance"]["corpus_sha256"],"snapshot")
        self.assertIsNone(paper["provenance"]["license"])
        document=client.get("/v1/documents/math-doc",headers=headers).json()
        self.assertEqual(document["versions"][0]["passage_ids"],["p0","p1"])
        passage=client.get("/v1/passages/p1",headers=headers).json()
        self.assertEqual(passage["document_authors"],["A. Author"])
        self.assertEqual(client.get("/v1/passages/missing",headers=headers).status_code,404)

    def test_cross_field_discovery_requires_a_known_source_field(self):
        response=self.client.post("/v1/discover",json={
            "problem":"Find a robust method for this research problem","scope":"cross"
        })
        self.assertEqual(response.status_code,422)
        good=self.client.post("/v1/discover",json={
            "problem":"Find a robust method for this research problem","scope":"cross",
            "source_field":"X","ranking":"embedding"
        }).json()
        self.assertEqual([row["id"] for row in good["results"]],["b"])

    def test_product_endpoint_supports_hashed_bearer_auth(self):
        digest=hashlib.sha256(b"secret-test-key").hexdigest()
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,api_key_hashes=[digest])
        client=TestClient(app);body={"problem":"Find a robust method for this research problem",
                                     "ranking":"embedding"}
        self.assertEqual(client.post("/v1/discover",json=body).status_code,401)
        self.assertEqual(client.post("/v1/discover",json=body,
                         headers={"Authorization":"Bearer wrong"}).status_code,401)
        self.assertEqual(client.post("/v1/discover",json=body,
                         headers={"Authorization":"Bearer secret-test-key"}).status_code,200)

    def test_invalid_api_key_digest_fails_at_startup(self):
        with self.assertRaises(ValueError):
            create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,api_key_hashes=["plaintext-secret"])

    def test_durable_discovery_job_lifecycle(self):
        store=JobStore(Path(self.tmp.name)/"jobs.sqlite3")
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,job_store=store)
        client=TestClient(app)
        created=client.post("/v1/discoveries",json={
            "problem":"Find a robust method for this research problem","ranking":"embedding","top_k":2
        })
        self.assertEqual(created.status_code,202)
        job_id=created.json()["id"]
        self.assertEqual(created.json()["status"],"queued")
        self.assertIsNone(created.json()["response"])
        self.assertTrue(run_once(store,"test-worker",lambda body:
                        app.state.execute_discovery(DiscoveryRequest.model_validate(body))))
        finished=client.get(f"/v1/discoveries/{job_id}").json()
        self.assertEqual(finished["status"],"succeeded")
        self.assertEqual(len(finished["response"]["results"]),2)

    def test_unconfigured_queue_is_explicit(self):
        response=self.client.post("/v1/discoveries",json={
            "problem":"Find a robust method for this research problem","ranking":"embedding"
        })
        self.assertEqual(response.status_code,503)

    def test_discovery_jobs_are_isolated_by_api_key(self):
        hashes=[hashlib.sha256(key.encode()).hexdigest() for key in ("lab-a-key","lab-b-key")]
        store=JobStore(Path(self.tmp.name)/"tenant-jobs.sqlite3")
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,api_key_hashes=hashes,job_store=store)
        client=TestClient(app);body={"problem":"A private research problem","ranking":"embedding"}
        created=client.post("/v1/discoveries",json=body,
                            headers={"Authorization":"Bearer lab-a-key"}).json()
        self.assertEqual(client.get(f"/v1/discoveries/{created['id']}",
                         headers={"Authorization":"Bearer lab-a-key"}).status_code,200)
        self.assertEqual(client.get(f"/v1/discoveries/{created['id']}",
                         headers={"Authorization":"Bearer lab-b-key"}).status_code,404)

    def test_request_ids_metrics_and_durable_tenant_quota(self):
        quota=QuotaStore(Path(self.tmp.name)/"quota.sqlite3")
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,quota_store=quota,daily_request_quota=1)
        client=TestClient(app);body={"problem":"A private research problem","ranking":"embedding"}
        supplied_id="a"*32
        first=client.post("/v1/discover",json=body,headers={"x-request-id":supplied_id})
        self.assertEqual(first.status_code,200)
        self.assertEqual(first.headers["x-request-id"],supplied_id)
        self.assertEqual(first.json()["quota"]["remaining"],0)
        limited=client.post("/v1/discover",json=body)
        self.assertEqual(limited.status_code,429)
        self.assertIn("Retry-After",limited.headers)
        self.assertRegex(limited.headers["x-request-id"],r"^[0-9a-f]{32}$")
        rows=app.state.metrics.snapshot()
        self.assertEqual(sum(row["requests"] for row in rows if row["route"]=="/v1/discover"),2)

    def test_quota_requires_durable_store(self):
        with self.assertRaises(ValueError):
            create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,daily_request_quota=10)

    def test_external_retrieval_backend_preserves_scores_and_order(self):
        backend=FakeRetrievalBackend()
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,retrieval_backend=backend)
        data=TestClient(app).post("/v1/discover",json={
            "problem":"A private research problem","ranking":"embedding","top_k":2
        }).json()
        self.assertEqual([row["id"] for row in data["results"]],["c","b"])
        self.assertEqual([row["retrieval_score"] for row in data["results"]],[.99,.88])
        self.assertEqual(backend.calls,[('all',None,(),8)])

    def test_math_discovery_returns_exact_evidence_provenance_and_reranks(self):
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test","max_seq_length":512},self.corpus,self.fields,
                       self.encoder,self.path,math_index=FakeMathIndex(),reranker=FakeReranker(),rerank_depth=2)
        data=TestClient(app).post("/v1/math/discover",json={
            "problem":"Find a proof technique for this conjecture","kinds":["theorem","proof"],
            "ranking":"llm","top_k":2}).json()
        self.assertEqual([row["passage_id"] for row in data["results"]],["p1","p0"])
        self.assertEqual(data["results"][0]["source_url"],"https://example.org/math")
        self.assertEqual(data["results"][0]["license"],"CC-BY")
        self.assertEqual(data["results"][0]["final_rank"],1)
        self.assertEqual(data["results"][0]["retrieval_rank"],2)
        self.assertEqual(data["ranking"]["applied"],"llm")

    def test_unconfigured_math_index_is_explicit(self):
        response=self.client.post("/v1/math/discover",json={
            "problem":"Find a proof technique for this conjecture","ranking":"embedding"})
        self.assertEqual(response.status_code,503)

    def test_capability_contract_is_machine_readable_and_contains_no_secrets(self):
        app=create_app(self.ids,np.array([[1,0],[.8,.6],[.6,.8]],dtype=np.float32),
                       {"model":"test-model","revision":"test-revision","dimension":2,"max_seq_length":512},
                       self.corpus,self.fields,self.encoder,self.path,math_index=FakeMathIndex(),
                       reranker=FakeReranker(),rerank_depth=2)
        body=TestClient(app).get("/v1/models").json()
        self.assertEqual(body["retrieval"]["revision"],"test-revision")
        self.assertEqual(body["reranking"]["candidate_depth"],2)
        self.assertTrue(body["mathematics"]["configured"])
        self.assertNotIn("api_key",json.dumps(body).lower())

if __name__ == "__main__": unittest.main()
