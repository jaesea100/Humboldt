import json
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch
import httpx
import deepseek_review as d


class DeepSeekReviewTests(unittest.TestCase):
    def test_all_packets_resume_and_scoring(self):
        cards=d.load_cards()
        from blind_llm import rankings
        expected=rankings()
        calls=[]
        def fake(req):
            self.assertEqual(req.url.host,'api.deepseek.com')
            if req.method=='GET':return httpx.Response(200,json={'data':[{'id':d.MODEL}]})
            payload=json.loads(req.content)
            self.assertEqual(set(json.loads(payload['messages'][1]['content'])),{'question','A','B','C'})
            rank=expected[len(calls)]
            calls.append(rank)
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{
                'content':json.dumps({'order':rank}),'reasoning_content':'DO_NOT_RECORD'}}],
                'usage':{'prompt_tokens':420,'completion_tokens':120}})
        with redirect_stdout(StringIO()),tempfile.TemporaryDirectory() as folder,httpx.Client(transport=httpx.MockTransport(fake)) as client:
            p=Path(folder)
            with patch.object(d,'LIMIT',d.reserve(d.request(cards[0]))):
                with self.assertRaises(RuntimeError):d.collect(client,cards,p)
            self.assertGreater(len(calls),0)
            out,spend=d.collect(client,cards,p)
            self.assertEqual(d.collect(client,cards,p),(out,spend))
            self.assertEqual(len(calls),175)
            self.assertEqual(out,expected)
            self.assertEqual(spend,d.cost(420,120)*175)
            self.assertNotIn('DO_NOT_RECORD',(p/'events.jsonl').read_text())
            report=d.evaluate(out)
            self.assertEqual(report['top1']['deepseek'],76)
            self.assertEqual(report['top1']['bge'],63)
            self.assertEqual(report['exploratory_vs_chat']['delta'],0)

    def test_bad_answer(self):
        for payload in ['{"order":"AAA"}','{"order":"AB"}','bad']:
            with self.assertRaises(ValueError):
                d.parse({'choices':[{'finish_reason':'stop','message':{'content':payload}}]})

    def test_failed_preflight_no_spend(self):
        with tempfile.TemporaryDirectory() as folder,httpx.Client(transport=httpx.MockTransport(
                lambda req:httpx.Response(401))) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                d.collect(client,[{'question':'test','options':['a','b','c']}],Path(folder))
            self.assertFalse((Path(folder)/'events.jsonl').exists())

    def test_order_variants(self):
        for value in (['C','B','A'],'C > B > A','C, B, A','cba'):
            self.assertEqual(d.parse({'choices':[{'finish_reason':'stop','message':{
                'content':json.dumps({'order':value})}}]}),'CBA')

    def test_cache_and_rejected_response(self):
        card={'question':'test','options':['a','b','c']}
        answers=iter(['AAA',['B','A','C']])
        def fake(req):
            if req.method=='GET':return httpx.Response(200,json={'data':[{'id':d.MODEL}]})
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{
                'content':json.dumps({'order':next(answers)})}}],
                'usage':{'prompt_tokens':300,'completion_tokens':100,
                         'prompt_cache_hit_tokens':200,'prompt_cache_miss_tokens':100}})
        with tempfile.TemporaryDirectory() as folder,httpx.Client(transport=httpx.MockTransport(fake)) as client:
            p=Path(folder)
            self.assertEqual(d.collect(client,[card],p),(['BAC'],304))
            self.assertEqual(d.collect(None,[card],p),(['BAC'],304))
            self.assertEqual(d.cache_stats(p/'events.jsonl')['hit_tokens'],400)
            with self.assertRaises(RuntimeError):
                d.collect(None,[dict(card,question='changed')],p)

    def test_inconsistent_usage(self):
        for hit in (-1,301,True,200):
            self.assertEqual(d.cache_usage(dict(prompt_tokens=300,prompt_cache_hit_tokens=hit,
                                               prompt_cache_miss_tokens=20)),{})

    def test_resume_truncated_and_reset_after_success(self):
        cards=[dict(question=str(i),options=['a','b','c']) for i in range(7)]
        limits=[]
        def fake(req):
            if req.method=='GET':return httpx.Response(200,json={'data':[{'id':d.MODEL}]})
            n=json.loads(req.content)['max_tokens']
            limits.append(n)
            return httpx.Response(200,json={'choices':[{'finish_reason':'length' if n<2048 else 'stop',
                'message':{'content':'{"order":"ABC"}'}}],'usage':{'prompt_tokens':300,'completion_tokens':n}})
        with tempfile.TemporaryDirectory() as folder,httpx.Client(transport=httpx.MockTransport(fake)) as client:
            p=Path(folder)
            d.append(p/'events.jsonl',dict(signature=d.key(list(map(d.request,cards))),attempt=0,
                index=0,cost=1300,rejected='length'))
            orders,spend=d.collect(client,cards,p)
            self.assertEqual(limits,[2048]+[1024,2048]*6)
            self.assertEqual(orders,['ABC']*7)
            self.assertEqual(spend,1300+sum(d.cost(300,n) for n in limits))
            payload=d.request(cards[0])
            self.assertGreater(d.reserve(dict(payload,max_tokens=4096)),d.reserve(payload)+3000)
