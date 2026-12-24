import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from reranking import (CachedReranker, OpenAIReranker, OpenAILeanReranker, DeepSeekReranker, CascadeReranker, CascadeRerankError, LEAN_PROMPT_VERSION,
                       LEAN_INSTRUCTION, PROMPT_VERSION, RerankDecision,
                       request_key, validate_decision)


class ReverseReranker:
    model="test/reverse"
    prompt_version=PROMPT_VERSION
    def __init__(self):self.calls=0
    def rerank(self,query,candidates):
        self.calls+=1
        return RerankDecision(tuple(c["id"] for c in reversed(candidates)),self.model,self.prompt_version)


class FakeResponses:
    def __init__(self, output):self.output=output;self.calls=[]
    def create(self,**kwargs):self.calls.append(kwargs);return self.output


class FakeOpenAI:
    def __init__(self,output):self.responses=FakeResponses(output)


class RerankingTests(unittest.TestCase):
    def setUp(self):
        self.candidates=[{"id":"a","title":"A","abstract":"one"},
                         {"id":"b","title":"B","abstract":"two"}]

    def test_validation_requires_a_permutation(self):
        with self.assertRaises(ValueError):
            validate_decision(RerankDecision(("a","a"),"model"),self.candidates)

    def test_request_key_covers_query_text_and_provenance(self):
        base=request_key("query",self.candidates,"model")
        self.assertNotEqual(base,request_key("changed",self.candidates,"model"))
        self.assertNotEqual(base,request_key("query",self.candidates,"other"))

    def test_cache_is_content_addressed_and_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            delegate=ReverseReranker();cached=CachedReranker(delegate,Path(tmp))
            first=cached.rerank("query",self.candidates)
            second=cached.rerank("query",self.candidates)
            self.assertEqual(first.ordered_ids,("b","a"))
            self.assertFalse(first.cache_hit);self.assertTrue(second.cache_hit)
            self.assertEqual(delegate.calls,1)
            row=json.loads(next(Path(tmp).glob("*.json")).read_text())
            self.assertEqual(row["model"],delegate.model)

    def test_cascade_considers_50_preserves_remainder_and_usage(self):
        class MeteredReranker:
            model="test/metered"
            prompt_version=PROMPT_VERSION
            def __init__(self):self.lists=[]
            def rerank(self,query,items):
                ids=tuple(row["id"] for row in items)
                self.lists.append(ids)
                return RerankDecision(tuple(reversed(ids)),self.model,self.prompt_version,False,
                                      str(len(self.lists)),100,10)
        candidates=[{"id":str(i),"title":"test","abstract":"text"} for i in range(50)]
        delegate=MeteredReranker()
        with tempfile.TemporaryDirectory() as temp:
            cascade=CascadeReranker(CachedReranker(delegate,Path(temp)))
            decision,shallow=cascade.rerank_with_shallow("problem",candidates)
            self.assertEqual([len(group) for group in delegate.lists],[10,10,10,10,10,20])
            self.assertEqual(shallow.ordered_ids,tuple(str(i) for i in reversed(range(10))))
            finalists={str(i) for i in range(50) if i%10>=6}
            self.assertEqual(set(decision.ordered_ids[:20]),finalists)
            self.assertEqual(decision.ordered_ids[20:],tuple(str(i) for i in range(50) if str(i) not in finalists))
            self.assertEqual((decision.stage_count,decision.provider_calls,decision.input_tokens,decision.output_tokens),(6,6,600,60))
            self.assertEqual((decision.provider_input_tokens,decision.provider_output_tokens),(600,60))
            replay=cascade.rerank("problem",candidates)
            self.assertEqual(replay.ordered_ids,decision.ordered_ids)
            self.assertEqual(replay.provider_calls,0)
            self.assertEqual(replay.provider_input_tokens,0)
            self.assertTrue(replay.cache_hit)
            self.assertEqual(len(delegate.lists),6)

    def test_cascade_failure_reports_completed_stages(self):
        class BrokenAfterOne(ReverseReranker):
            def rerank(self,query,candidates):
                if self.calls:raise TimeoutError("unavailable")
                return super().rerank(query,candidates)
        delegate=BrokenAfterOne()
        with self.assertRaises(CascadeRerankError) as error:
            CascadeReranker(delegate).rerank("problem",[{"id":str(i)} for i in range(50)])
        self.assertEqual(len(error.exception.completed),1)
        self.assertEqual(error.exception.cause_type,"TimeoutError")

    def test_concurrent_cache_miss_calls_provider_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from time import sleep
        class SlowReranker(ReverseReranker):
            def rerank(self,query,candidates):
                sleep(.05)
                return super().rerank(query,candidates)
        with tempfile.TemporaryDirectory() as tmp:
            delegate=SlowReranker()
            wrappers=[CachedReranker(delegate,Path(tmp)) for _ in range(16)]
            with ThreadPoolExecutor(max_workers=16) as pool:
                decisions=list(pool.map(lambda wrapped:wrapped.rerank("query",self.candidates),wrappers))
            self.assertEqual(delegate.calls,1)
            self.assertEqual(sum(not d.cache_hit for d in decisions),1)
            self.assertTrue(all(d.ordered_ids==("b","a") for d in decisions))

    def test_openai_adapter_is_stateless_structured_and_metered(self):
        output=SimpleNamespace(status="completed",output_text='{"ordered_ids":["C02","C01"]}',
                               id="resp_123",usage=SimpleNamespace(input_tokens=41,output_tokens=9))
        client=FakeOpenAI(output)
        decision=OpenAIReranker("test/model",client=client).rerank("query",self.candidates)
        self.assertEqual((decision.request_id,decision.input_tokens,decision.output_tokens),
                         ("resp_123",41,9))
        request=client.responses.calls[0]
        packet=json.loads(request["input"][1]["content"])
        self.assertTrue(all(set(c)=={"label","title","abstract"} for c in packet["candidates"]))
        self.assertEqual(decision.ordered_ids,tuple(c["title"].lower() for c in reversed(packet["candidates"])))
        OpenAIReranker("test/model",client=client).rerank("query",list(reversed(self.candidates)))
        reordered_packet=json.loads(client.responses.calls[1]["input"][1]["content"])
        self.assertEqual(packet,reordered_packet)
        self.assertFalse(request["store"])
        self.assertEqual(request["text"]["format"]["type"],"json_schema")
        self.assertTrue(request["text"]["format"]["strict"])
        self.assertEqual(request["text"]["format"]["schema"]["properties"]["ordered_ids"]["minItems"],2)
        self.assertEqual(request["text"]["format"]["schema"]["properties"]["ordered_ids"]["items"]["enum"],["C01","C02"])
        self.assertEqual(len(request["prompt_cache_key"]),64)

    def test_deepseek_adapter_validates_and_blinds(self):
        import httpx
        calls=[]
        def handle(request):
            payload=json.loads(request.content)
            calls.append(payload)
            packet=json.loads(payload["messages"][1]["content"])
            labels=[candidate["label"] for candidate in packet["candidates"]]
            return httpx.Response(200,json={"model":"deepseek-v4-pro","id":"fixture",
                "choices":[{"finish_reason":"stop","message":{"content":json.dumps({"ordered_ids":labels[::-1]})}}],
                "usage":{"prompt_tokens":100,"completion_tokens":25}})
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            adapter=DeepSeekReranker("deepseek-v4-pro",client=client)
            decision=adapter.rerank("research problem",self.candidates)
            packet=json.loads(calls[0]["messages"][1]["content"])
            self.assertEqual(decision.ordered_ids,tuple(c["title"].lower() for c in reversed(packet["candidates"])))
            self.assertTrue(all(set(c)=={"label","title","abstract"} for c in packet["candidates"]))
            self.assertEqual((decision.input_tokens,decision.output_tokens),(100,25))
            self.assertEqual(calls[0]["response_format"],{"type":"json_object"})
            self.assertEqual(calls[0]["thinking"],{"type":"enabled"})
            self.assertNotEqual(adapter.prompt_version,DeepSeekReranker("deepseek-v4-pro",client=client,max_output_tokens=1024).prompt_version)

    def test_provider_balance_failure_short_circuits_repeat_calls(self):
        import httpx
        from deepseek_transport import DeepSeekRejected
        calls=[]
        def handle(request):
            calls.append(request);return httpx.Response(402,json={"error":{"code":"insufficient_balance_error"}})
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            adapter=DeepSeekReranker("deepseek-v4-pro",client=client)
            for _ in range(2):
                with self.assertRaises(DeepSeekRejected) as failure:adapter.rerank("query",self.candidates)
                self.assertEqual(failure.exception.status_code,402)
                self.assertEqual(failure.exception.reason,"insufficient_balance")
            self.assertEqual(len(calls),1)

    def test_deepseek_adapter_rejects_invalid_order_or_model(self):
        import httpx
        for response_model,order in (("deepseek-flash",["C01","C02"]),("deepseek-v4-pro",["C01","C01"])):
            def handle(request):
                return httpx.Response(200,json={"model":response_model,"choices":[{"finish_reason":"stop",
                    "message":{"content":json.dumps({"ordered_ids":order})}}],
                    "usage":{"prompt_tokens":100,"completion_tokens":25}})
            with httpx.Client(transport=httpx.MockTransport(handle)) as client:
                with self.assertRaises(ValueError):
                    DeepSeekReranker("deepseek-v4-pro",client=client).rerank("query",self.candidates)

    def test_lean_prompt_and_cache_are_distinct(self):
        output=SimpleNamespace(status="completed",output_text='{"ordered_ids":["C01","C02"]}',
                               id="resp_123",usage=None)
        client=FakeOpenAI(output)
        with tempfile.TemporaryDirectory() as tmp:
            generic=CachedReranker(OpenAIReranker("test/model",client=client),Path(tmp))
            lean=CachedReranker(OpenAILeanReranker("test/model",client=client),Path(tmp))
            generic.rerank("proof state",self.candidates)
            decision=lean.rerank("proof state",self.candidates)
            self.assertEqual(decision.prompt_version,LEAN_PROMPT_VERSION)
            self.assertFalse(decision.cache_hit)
            self.assertIn(LEAN_INSTRUCTION,client.responses.calls[-1]["input"][0]["content"])
            self.assertTrue(lean.rerank("proof state",self.candidates).cache_hit)
            self.assertEqual(len(client.responses.calls),2)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))),2)

    def test_openai_adapter_rejects_incomplete_or_invalid_output(self):
        incomplete=FakeOpenAI(SimpleNamespace(status="incomplete",output_text="",id="resp_bad",usage=None))
        with self.assertRaises(RuntimeError):
            OpenAIReranker("test/model",client=incomplete).rerank("query",self.candidates)
        invalid=FakeOpenAI(SimpleNamespace(status="completed",output_text='{"ordered_ids":["C01","C01"]}',
                                            id="resp_bad",usage=None))
        with self.assertRaises(ValueError):
            OpenAIReranker("test/model",client=invalid).rerank("query",self.candidates)


if __name__=="__main__":unittest.main()
