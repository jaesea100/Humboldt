import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from fastapi.testclient import TestClient

from app_v2 import create_app
from evidence_explanation import OpenAIExplainer, DeepSeekExplainer, validate_evidence


TEXT="The source applies a compactness argument to extract a finite subcover."
QUOTE="compactness argument to extract a finite subcover"


def valid(quote=QUOTE):
    return {"status":"candidate_hypothesis","source_technique":"Compactness",
            "proposed_application":"Try a compactness reduction.","assumptions":["The domain is compact."],
            "limitations":["Compactness is unverified in the target."],"verification_steps":["Prove compactness."],"quotes":[quote]}


class Responses:
    def __init__(self,raw):self.raw=raw;self.calls=[]
    def create(self,**kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(status="completed",output_text=json.dumps(self.raw),id="test-response",
                               usage=SimpleNamespace(input_tokens=31,output_tokens=42))


class ExplanationTests(unittest.TestCase):
    def test_exact_source_validation_and_cache(self):
        source={"id":"a","title":"Test","text":TEXT}
        with tempfile.TemporaryDirectory() as temp:
            responses=Responses(valid());explainer=OpenAIExplainer("test/model",client=SimpleNamespace(responses=responses),cache_dir=Path(temp))
            result=explainer.explain("Find a finite reduction",source)
            citation=result["citations"][0]
            self.assertEqual(TEXT[citation["char_start"]:citation["char_end"]],QUOTE)
            self.assertFalse(responses.calls[0]["store"])
            self.assertTrue(explainer.explain("Find a finite reduction",source)["generation"]["cache_hit"])
            self.assertEqual(len(responses.calls),1)
        with self.assertRaises(ValueError):validate_evidence(valid("fabricated support sentence"),TEXT)

    def test_deepseek_pass_context_never_becomes_quote_evidence(self):
        import httpx
        calls=[];output=valid()
        def handle(request):
            payload=json.loads(request.content);calls.append(payload)
            return httpx.Response(200,json={"model":"deepseek-v4-pro","id":"fixture",
                "choices":[{"finish_reason":"stop","message":{"content":json.dumps(output)}}],
                "usage":{"prompt_tokens":120,"completion_tokens":60}})
        with tempfile.TemporaryDirectory() as temp, httpx.Client(transport=httpx.MockTransport(handle)) as client:
            explainer=DeepSeekExplainer("deepseek-v4-pro",client=client,cache_dir=Path(temp))
            source={"id":"a","title":"Public paper","text":TEXT,"derived_context":{"pass_2":{"causal_summary":"An unsupported synthetic explanation."}}}
            result=explainer.explain("Find a finite reduction",source)
            self.assertTrue(result["generation"]["derived_context_included"])
            self.assertEqual(result["citations"][0]["quote"],QUOTE)
            packet=json.loads(calls[0]["messages"][1]["content"])
            self.assertIn("derived_extractions",packet)
            self.assertTrue(explainer.explain("Find a finite reduction",source)["generation"]["cache_hit"])
            self.assertEqual(len(calls),1)
            output=valid("An unsupported synthetic explanation.")
            with self.assertRaises(ValueError):explainer.explain("Test a different research problem",source)

    def test_unfunded_explanation_is_explicitly_unavailable(self):
        from deepseek_transport import DeepSeekRejected
        class Unfunded:
            def explain(self,problem,source):raise DeepSeekRejected(402,"insufficient_balance",60)
        app=create_app(["a"],np.array([[1,0]],dtype=np.float32),{"model":"test","max_seq_length":512},
                       {"a":{"title":"A","abstract":TEXT}},{"a":"math"},None,explainer=Unfunded())
        with TestClient(app) as client:
            response=client.post('/v1/evidence/explain',json={'problem':'Find a finite reduction of this problem','source_kind':'paper','source_id':'a'})
        self.assertEqual(response.status_code,503)
        self.assertEqual(response.json()['detail']['provider_status'],402)
        self.assertEqual(response.json()['detail']['provider_error'],'insufficient_balance')

    def test_api_rejects_invalid_quote_and_exposes_unverified_status(self):
        responses=Responses(valid());explainer=OpenAIExplainer("test/model",client=SimpleNamespace(responses=responses))
        app=create_app(["a"],np.array([[1,0]],dtype=np.float32),{"model":"test","max_seq_length":512},
                       {"a":{"title":"A","abstract":TEXT}},{"a":"math"},None,explainer=explainer)
        client=TestClient(app);request={"problem":"Find a finite reduction of this problem","source_kind":"paper","source_id":"a"}
        result=client.post("/v1/evidence/explain",json=request)
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()["scientific_status"],"unverified_hypothesis")
        citation=result.json()["hypothesis"]["citations"][0]
        self.assertEqual(TEXT[citation["source_char_start"]:citation["source_char_end"]],QUOTE)
        responses.raw=valid("fabricated support sentence")
        self.assertEqual(client.post("/v1/evidence/explain",json=request).status_code,503)
        self.assertEqual(client.post("/v1/evidence/explain",json=request|{"source_id":"missing"}).status_code,404)


if __name__=="__main__":unittest.main()
