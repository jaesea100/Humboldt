import unittest
from types import SimpleNamespace

import numpy as np

from retrieval import QdrantBackend

SOURCE_HASH="a"*64


class FakeResponse:
    def __init__(self,payload):self.payload=payload
    def raise_for_status(self):pass
    def json(self):return self.payload


class FakeClient:
    def __init__(self,payload):self.payload=payload;self.calls=[]
    def post(self,url,**kwargs):self.calls.append((url,kwargs));return FakeResponse(self.payload)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.vector=np.zeros(1024,dtype=np.float32);self.vector[0]=1
        self.payload={"result":{"points":[
            {"id":"uuid-a","score":.91,"payload":{"paper_id":"a","index_revision":"rev","source_sha256":SOURCE_HASH}},
            {"id":"uuid-b","score":.82,"payload":{"paper_id":"b","index_revision":"rev","source_sha256":SOURCE_HASH}},
        ]}}

    def test_qdrant_query_has_revision_cross_field_and_exclusion_filters(self):
        client=FakeClient(self.payload)
        backend=QdrantBackend("https://vector.example","research","rev",["a","b"],source_sha256=SOURCE_HASH,client=client)
        self.assertEqual(backend.query(self.vector,"cross","physics",["c"],2),[("a",.91),("b",.82)])
        url,request=client.calls[0];body=request["json"]
        self.assertEqual(url,"https://vector.example/collections/research/points/query")
        self.assertEqual(body["limit"],2);self.assertFalse(body["with_vector"])
        self.assertIn({"key":"index_revision","match":{"value":"rev"}},body["filter"]["must"])
        self.assertIn({"key":"source_sha256","match":{"value":SOURCE_HASH}},body["filter"]["must"])
        self.assertIn({"key":"has_field","match":{"value":True}},body["filter"]["must"])
        self.assertIn({"key":"field","match":{"value":"physics"}},body["filter"]["must_not"])
        self.assertIn({"key":"paper_id","match":{"any":["c"]}},body["filter"]["must_not"])

    def test_qdrant_rejects_stale_unknown_duplicate_or_invalid_points(self):
        for points in (
            [{"score":1,"payload":{"paper_id":"unknown","index_revision":"rev"}}],
            [{"score":1,"payload":{"paper_id":"a","index_revision":"old"}}],
            [{"score":1,"payload":{"paper_id":"a","index_revision":"rev"}},
             {"score":.9,"payload":{"paper_id":"a","index_revision":"rev"}}],
            [{"score":float("nan"),"payload":{"paper_id":"a","index_revision":"rev"}}],
            [{"score":1,"payload":{"paper_id":"a","index_revision":"rev","source_sha256":"b"*64}}],
        ):
            backend=QdrantBackend("http://localhost:6333","research","rev",["a"],
                                  source_sha256=SOURCE_HASH,client=FakeClient({"result":{"points":points}}))
            with self.assertRaises(RuntimeError):backend.query(self.vector)

    def test_qdrant_validates_query_vector_and_configuration(self):
        with self.assertRaises(ValueError):QdrantBackend("file:///tmp/q","x","rev",["a"],source_sha256=SOURCE_HASH)
        backend=QdrantBackend("http://localhost:6333","x","rev",["a"],source_sha256=SOURCE_HASH,client=FakeClient(self.payload))
        with self.assertRaises(ValueError):backend.query(np.ones(2))


if __name__=="__main__":unittest.main()
