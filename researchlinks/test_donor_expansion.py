import ast
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

from donor_expansion import abstract_from, SOURCE_TAG


class DonorExpansionTests(unittest.TestCase):
    def test_abstract_reconstruction_fails_closed(self):
        self.assertEqual(abstract_from({'Network':[0,2],'models':[1]}),'Network models Network')
        self.assertIsNone(abstract_from({'a':[0],'b':[2]}))
        self.assertIsNone(abstract_from({'a':[0],'b':[0]}))

    def test_legacy_p2_can_fill_abstract_only_row_without_overwrite(self):
        source=Path(__file__).resolve().parent.parent/'Puzzle/embed_p2.py'
        tree=ast.parse(source.read_text());fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='embed_paper_p2')
        calls=[];records={'raw':{'paper_id':'raw','vector_abstract':[.3],'vector_canonical':None},
                         'complete':{'paper_id':'complete','vector_abstract':[.4],'vector_canonical':[.9]}}
        class Query:
            def upsert(self,record,**kwargs):
                calls.append(('upsert',kwargs));records.setdefault(record['paper_id'],dict(record));return self
            def update(self,record):self.pending=record;return self
            def eq(self,key,value):self.pid=value;return self
            def is_(self,key,value):
                self.null_field=key
                if records[self.pid].get(key) is None:records[self.pid].update(self.pending)
                return self
            def execute(self):return SimpleNamespace(data=[])
        namespace={'supabase':SimpleNamespace(table=lambda _:Query()),'embed_text':lambda _: [0.5]}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace)
        method=namespace['embed_paper_p2']
        self.assertTrue(method({'paper_id':'raw','canonical_sentence':'text'}))
        self.assertTrue(method({'paper_id':'complete','canonical_sentence':'text'}))
        self.assertEqual(records['raw']['vector_abstract'],[.3]);self.assertEqual(records['raw']['vector_canonical'],[.5])
        self.assertEqual(records['complete']['vector_abstract'],[.4]);self.assertEqual(records['complete']['vector_canonical'],[.9])
        self.assertTrue(all(kwargs['ignore_duplicates'] for _,kwargs in calls))


if __name__=='__main__':unittest.main()
