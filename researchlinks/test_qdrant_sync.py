import unittest
import numpy as np

from qdrant_sync import point_id, publish


class Response:
    def __init__(self,status_code,payload=None):
        self.status_code=status_code;self.payload=payload or {};self.content=b"x"
    def json(self):return self.payload


class Client:
    def __init__(self):self.calls=[]
    def get(self,url):
        self.calls.append(("GET",url,{}));return Response(404)
    def request(self,method,url,**kwargs):
        self.calls.append((method,url,kwargs))
        if url.endswith("/points/count"):return Response(200,{"result":{"count":2}})
        return Response(200,{"status":"ok"})


class QdrantSyncTests(unittest.TestCase):
    def test_publish_creates_indexes_upserts_and_verifies_revision(self):
        vectors=np.zeros((2,1024),dtype=np.float32);vectors[:,0]=1
        meta={"revision":"rev","source_sha256":"source"};client=Client()
        result=publish("https://vector.example","papers",client,["a","b"],vectors,meta,
                       {"a":"math"},batch_size=1)
        self.assertEqual(result["count"],2)
        creates=[call for call in client.calls if call[0]=="PUT" and call[1].endswith("/papers")]
        self.assertEqual(creates[0][2]["json"]["vectors"],{"size":1024,"distance":"Cosine"})
        upserts=[call for call in client.calls if call[1].endswith("/points")]
        self.assertEqual(len(upserts),2)
        first=upserts[0][2]["json"]["points"][0]
        self.assertEqual(first["id"],point_id("a"))
        self.assertEqual(first["payload"]["field"],"math")
        self.assertTrue(first["payload"]["has_field"])
        second=upserts[1][2]["json"]["points"][0]
        self.assertFalse(second["payload"]["has_field"])

    def test_point_ids_are_stable_and_snapshot_validation_is_strict(self):
        self.assertEqual(point_id("a"),point_id("a"));self.assertNotEqual(point_id("a"),point_id("b"))
        with self.assertRaises(ValueError):
            publish("http://x","c",Client(),["a","a"],np.zeros((2,1024)),
                    {"revision":"r","source_sha256":"s"},{})


if __name__=="__main__":unittest.main()
