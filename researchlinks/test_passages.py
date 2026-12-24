import re
import unittest

from document_units import Unit
from passages import chunk_unit


class WordTokenizer:
    def num_special_tokens_to_add(self,pair=False):return 2
    def __call__(self,text,**kwargs):
        return {"offset_mapping":[match.span() for match in re.finditer(r"\S+",text)]}


def unit(text):
    return Unit("u1","doc","v1","proof",None,text,100,100+len(text),0,None,"hash")


class PassageTests(unittest.TestCase):
    def test_long_unit_is_bounded_overlapped_and_exactly_mapped(self):
        text=" ".join(f"token{i}" for i in range(25));source="x"*100+text
        passages=chunk_unit(unit(text),WordTokenizer(),max_tokens=10,overlap_tokens=2)
        self.assertEqual([p.token_count for p in passages],[10,10,10,9])
        self.assertTrue(all(source[p.source_char_start:p.source_char_end]==p.text for p in passages))
        self.assertLess(passages[1].unit_char_start,passages[0].unit_char_end)
        self.assertEqual(passages[0].unit_char_start,0)
        self.assertEqual(passages[-1].unit_char_end,len(text))

    def test_short_unit_is_one_stable_passage(self):
        first=chunk_unit(unit("a short proof"),WordTokenizer(),max_tokens=10,overlap_tokens=2)
        second=chunk_unit(unit("a short proof"),WordTokenizer(),max_tokens=10,overlap_tokens=2)
        self.assertEqual(first,second);self.assertEqual(len(first),1)
        self.assertEqual(first[0].token_count,5)

    def test_invalid_window_is_rejected(self):
        with self.assertRaises(ValueError):chunk_unit(unit("some text"),WordTokenizer(),max_tokens=8,overlap_tokens=6)


if __name__=="__main__":unittest.main()
