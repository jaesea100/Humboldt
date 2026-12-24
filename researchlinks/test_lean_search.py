import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from fastapi.testclient import TestClient

from app_v2 import create_app
from lean_search import LeanLexicalIndex, build_lexical_index, top_positive
from lean_bm25 import LeanBM25Index, LeanFusionIndex, LeanStatementFusionIndex, build as build_bm25, tokens
from reranking import RerankDecision, LEAN_PROMPT_VERSION


class LeanSearchTests(unittest.TestCase):
    def test_top_positive_matches_full_sort_including_cutoff_ties(self):
        rng=np.random.default_rng(137)
        ids=[f"id-{i:04d}" for i in rng.permutation(1000)]
        for scores in (rng.integers(-1,8,size=1000),rng.random(1000),np.zeros(1000)):
            for limit in (1,20,100,1000):
                expected=sorted(np.flatnonzero(scores>0),key=lambda i:(-float(scores[i]),ids[i]))[:limit]
                self.assertEqual(top_positive(scores,ids,limit),expected)

    def test_index_roundtrip_and_api_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);corpus=root/"corpus.jsonl";index=root/"index"
            rows=[{"_id":"add_zero","text":"theorem Nat.add_zero (n : Nat) : n + 0 = n"},
                  {"_id":"mul_one","text":"theorem Nat.mul_one (n : Nat) : n * 1 = n"}]
            corpus.write_text("".join(json.dumps(row)+"\n" for row in rows))
            build_lexical_index(corpus,index,source="fixture",license_id="MIT")
            search=LeanLexicalIndex(corpus,index)
            result=search.query("⊢ Nat.add_zero n : n + 0 = n",limit=1)
            self.assertEqual(result[0][0]["_id"],"add_zero")
            corpus_fixture={"a":{"title":"A","abstract":"A sufficiently long test abstract for the application."}}
            app=create_app(["a"],np.array([[1,0]],dtype=np.float32),{"model":"test","max_seq_length":512},
                           corpus_fixture,{"a":"math"},None,lean_index=search)
            client=TestClient(app)
            response=client.post("/v1/lean/discover",json={"proof_state":"⊢ Nat.add_zero n : n + 0 = n","top_k":1})
            self.assertEqual(response.status_code,200)
            body=response.json();self.assertEqual(body["results"][0]["id"],"add_zero")
            self.assertEqual(body["results"][0]["provenance"]["license"],"MIT")
            self.assertEqual(client.get("/v1/models").json()["lean"]["declarations"],2)
            (index/"vocabulary.json").write_text("{}")
            with self.assertRaises(ValueError):LeanLexicalIndex(corpus,index)

    def test_lean_route_prefers_specific_reranker(self):
        class LeanRanker:
            model="fixture/lean"
            prompt_version=LEAN_PROMPT_VERSION

            def rerank(self, query, candidates):
                return RerankDecision(tuple(row["id"] for row in reversed(candidates)),
                                      self.model,self.prompt_version)

        class GenericRanker:
            def rerank(self, query, candidates):
                raise AssertionError("Generic reranker should not be selected")

        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);corpus=root/"corpus.jsonl"
            corpus.write_text(''.join(json.dumps(row)+"\n" for row in (
                {"_id":"a","text":"theorem Nat.add_zero (n : Nat) : n + 0 = n"},
                {"_id":"b","text":"theorem Nat.add_comm (n m : Nat) : n + m = m + n"})))
            build_lexical_index(corpus,root/"index",source="fixture",license_id="MIT")
            index=LeanLexicalIndex(corpus,root/"index")
            app=create_app(["p"],np.array([[1,0]],dtype=np.float32),{"model":"test","max_seq_length":512},
                           {"p":{"title":"A","abstract":"A sufficient abstract for the fixture."}},
                           {"p":"math"},None,reranker=GenericRanker(),lean_index=index,lean_reranker=LeanRanker())
            client=TestClient(app)
            payload={"proof_state":"Nat.add_zero n : n + 0 = n","top_k":2}
            before=client.post("/v1/lean/discover",json=payload).json()
            after=client.post("/v1/lean/discover",json={**payload,"ranking":"llm"}).json()
            self.assertEqual(after["ranking"]["model"],"fixture/lean")
            self.assertEqual(after["ranking"]["prompt_version"],LEAN_PROMPT_VERSION)
            self.assertEqual([r["id"] for r in after["results"]],
                             [r["id"] for r in reversed(before["results"])])
            self.assertEqual(client.get("/v1/models").json()["lean"]["reranking"]["model"],"fixture/lean")

    def test_bm25_and_fusion_have_distinct_provenance(self):
        self.assertTrue({"Nat.add_zero","Nat","add_zero","⊢","+"} <= set(tokens("⊢ Nat.add_zero n + 0")))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);corpus=root/"corpus.jsonl"
            corpus.write_text("".join(json.dumps(row)+"\n" for row in (
                {"_id":"zero","text":"theorem Nat.add_zero (n : Nat) : n + 0 = n"},
                {"_id":"one","text":"theorem Nat.mul_one (n : Nat) : n * 1 = n"})))
            build_lexical_index(corpus,root/"char",source="fixture",license_id="MIT")
            build_bm25(corpus,root/"bm25",source="fixture",license_id="MIT")
            char=LeanLexicalIndex(corpus,root/"char");bm25=LeanBM25Index(corpus,root/"bm25",shared_corpus=char)
            inverted=LeanLexicalIndex(corpus,root/"char",matrix_layout="csc")
            self.assertIs(char.records,bm25.records)
            self.assertEqual(char.query("Nat.add_zero n"),inverted.query("Nat.add_zero n"))
            fusion=LeanFusionIndex(char,bm25)
            self.assertEqual(bm25.query("Nat.add_zero n",limit=1)[0][0]["_id"],"zero")
            self.assertEqual(fusion.query("Nat.add_zero n",limit=1)[0][0]["_id"],"zero")
            app=create_app(["a"],np.array([[1,0]],dtype=np.float32),{"model":"test","max_seq_length":512},
                           {"a":{"title":"A","abstract":"A sufficient abstract for the fixture."}},{"a":"math"},None,
                           lean_index=char,lean_bm25_index=bm25,lean_statement_index=char,lean_statement_bm25_index=bm25)
            client=TestClient(app)
            for method,score_kind in (("bm25","bm25"),("fusion","reciprocal_rank_fusion"),
                                      ("statement_bm25","bm25"),("statement_fusion","reciprocal_rank_fusion")):
                result=client.post("/v1/lean/discover",json={"proof_state":"Nat.add_zero n","retrieval_method":method,"top_k":1})
                self.assertEqual(result.status_code,200)
                self.assertEqual(result.json()["retrieval"]["score_kind"],score_kind)
                self.assertEqual(result.json()["results"][0]["id"],"zero")
                if method.startswith("statement_"):
                    self.assertEqual(result.json()["results"][0]["source_kind"],"lean_statement")
            statement_fusion=LeanStatementFusionIndex(char,bm25)
            self.assertEqual(statement_fusion.metadata["method"],"lean_statement_three_list_rrf_v1")


if __name__=="__main__":unittest.main()
