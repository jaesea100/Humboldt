import json
from pathlib import Path
import re
import tempfile
import unittest

from build_math_index import load_passages
from document_units import segment_latex,serialize


class Tokenizer:
    def num_special_tokens_to_add(self,pair=False):return 2
    def __call__(self,text,**kwargs):return {"offset_mapping":[m.span() for m in re.finditer(r"\S+",text)]}


class MathIndexTests(unittest.TestCase):
    def test_ingested_units_become_stable_bounded_passages(self):
        source="\\section{Main}\n\\begin{theorem}\n"+" ".join(f"x{i}" for i in range(20))+"\n\\end{theorem}"
        document,units=segment_latex({"document_id":"d","title":"T","authors":["A. Author"],"source_url":"https://example.org/d",
            "license":"CC-BY","version":"v1","field":"math","source":source})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"units.jsonl";path.write_text(json.dumps(serialize(document,units))+"\n")
            first=load_passages(path,Tokenizer(),max_tokens=10,overlap_tokens=2)
            second=load_passages(path,Tokenizer(),max_tokens=10,overlap_tokens=2)
        self.assertEqual(first,second)
        self.assertTrue(all(p.token_count<=10 for p in first))
        self.assertEqual({p.document_id for p in first},{"d"})

    def test_duplicate_document_versions_are_rejected(self):
        source="\\section{Main}\nText"
        document,units=segment_latex({"document_id":"d","title":"T","authors":["A. Author"],"source_url":"https://example.org/d",
            "license":"CC-BY","version":"v1","field":"math","source":source})
        row=json.dumps(serialize(document,units))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"units.jsonl";path.write_text(row+"\n"+row+"\n")
            with self.assertRaises(ValueError):load_passages(path,Tokenizer(),max_tokens=10,overlap_tokens=2)


if __name__=="__main__":unittest.main()
