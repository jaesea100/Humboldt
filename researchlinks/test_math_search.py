import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fresh_index import digest_file
from math_search import MathIndex


class MathSearchTests(unittest.TestCase):
    def make_index(self,tmp):
        passages=Path(tmp)/"passages.jsonl"
        rows=[]
        for i,kind in enumerate(("theorem","proof","counterexample")):
            rows.append({"passage_id":f"p{i}","unit_id":f"u{i}","document_id":"d",
                "document_version":"v1","document_title":"T","document_authors":["A. Author"],"kind":kind,"heading":None,
                "text":f"text {i}","unit_char_start":0,"unit_char_end":6,
                "source_char_start":10*i,"source_char_end":10*i+6,"token_count":4,
                "source_sha256":"source","source_url":"https://example.org/d","license":"CC-BY"})
        passages.write_text("".join(json.dumps(row)+"\n" for row in rows))
        vectors=np.zeros((3,1024),dtype=np.float32);vectors[0,0]=1;vectors[1,1]=1
        vectors[2,0]=.6;vectors[2,1]=.8
        index=Path(tmp)/"index.npz"
        np.savez_compressed(index,ids=np.array(["p0","p1","p2"]),vectors=vectors,
            metadata=json.dumps({"format":1,"unit_schema":1,"passages_sha256":digest_file(passages)}))
        return index,passages

    def test_exact_search_and_kind_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            index,passages=self.make_index(tmp);search=MathIndex(index,passages)
            vector=np.zeros(1024,dtype=np.float32);vector[0]=1
            self.assertEqual([row[0]["passage_id"] for row in search.query(vector,limit=3)],
                             ["p0","p2","p1"])
            self.assertEqual(search.query(vector,limit=2,kinds=["proof"])[0][0]["passage_id"],"p1")

    def test_tampered_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            index,passages=self.make_index(tmp);passages.write_text(passages.read_text()+"\n")
            with self.assertRaises(ValueError):MathIndex(index,passages)


if __name__=="__main__":unittest.main()
