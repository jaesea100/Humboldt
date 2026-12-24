import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from prepare_arxiv_math import metadata_record,prepare,safe_tex


def xml(license_uri="http://creativecommons.org/licenses/by/4.0/"):
    return f'''<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
    <ListRecords><record><metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
    <id>1234.5678</id><created>2025-01-01</created><updated>2025-02-02</updated>
    <authors><author><keyname>Lovelace</keyname><forenames>Ada</forenames></author></authors>
    <title>A theorem</title><categories>math.LO cs.AI</categories><license>{license_uri}</license>
    <abstract>An abstract.</abstract></arXiv></metadata></record></ListRecords></OAI-PMH>'''.encode()


def archive(member="main.tex",kind=tarfile.REGTYPE):
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode="w:gz") as tar:
        readme=json.dumps({"sources":[{"usage":"toplevel","filename":"main.tex"}]}).encode()
        info=tarfile.TarInfo("00README.json");info.size=len(readme);tar.addfile(info,io.BytesIO(readme))
        content=b"\\section{Main}\n\\begin{theorem}True.\\end{theorem}"
        info=tarfile.TarInfo(member);info.type=kind;info.size=len(content)
        if kind==tarfile.SYMTYPE:info.linkname="elsewhere"
        tar.addfile(info,io.BytesIO(content) if kind==tarfile.REGTYPE else None)
    return data.getvalue()


class PrepareArxivTests(unittest.TestCase):
    def test_license_metadata_authors_and_safe_source_are_preserved(self):
        meta=metadata_record(xml(),"1234.5678")
        self.assertEqual(meta["authors"],["Ada Lovelace"])
        self.assertEqual(meta["license"],"CC-BY-4.0")
        name,source,members,included,top_hash=safe_tex(archive())
        self.assertEqual(name,"main.tex");self.assertIn(b"theorem",source)
        self.assertEqual(included,["main.tex"])
        self.assertEqual({x["name"] for x in members},{"00README.json","main.tex"})

    def test_default_arxiv_license_and_unsafe_archive_are_rejected(self):
        with self.assertRaises(PermissionError):
            metadata_record(xml("http://arxiv.org/licenses/nonexclusive-distrib/1.0/"),"1234.5678")
        with self.assertRaises(ValueError):safe_tex(archive("../main.tex"))
        with self.assertRaises(ValueError):safe_tex(archive("main.tex",tarfile.SYMTYPE))

    def test_prepare_writes_auditable_input_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);metadata=tmp/"oai.xml";source=tmp/"source.tar.gz"
            output=tmp/"input.jsonl";manifest=tmp/"manifest.json"
            metadata.write_bytes(xml());source.write_bytes(archive())
            audit=prepare(metadata,source,"1234.5678",output,manifest)
            row=json.loads(output.read_text());saved=json.loads(manifest.read_text())
            self.assertEqual(row["authors"],["Ada Lovelace"])
            self.assertEqual(saved["archive_sha256"],audit["archive_sha256"])
            self.assertEqual(saved["top_level"],"main.tex")
            with self.assertRaises(FileExistsError):prepare(metadata,source,"1234.5678",output,manifest)

    def test_includes_are_recursively_assembled_and_missing_or_cyclic_inputs_fail(self):
        def make(files):
            data=io.BytesIO()
            with tarfile.open(fileobj=data,mode="w:gz") as tar:
                readme=json.dumps({"sources":[{"usage":"toplevel","filename":"main.tex"}]}).encode()
                for name,content in {"00README.json":readme,**files}.items():
                    content=content.encode() if isinstance(content,str) else content
                    info=tarfile.TarInfo(name);info.size=len(content);tar.addfile(info,io.BytesIO(content))
            return data.getvalue()
        _,source,_,included,_=safe_tex(make({"main.tex":"Before \\input{parts/proof} After",
                                             "parts/proof.tex":"Proof text"}))
        self.assertIn(b"Proof text",source);self.assertEqual(included,["main.tex","parts/proof.tex"])
        with self.assertRaises(ValueError):safe_tex(make({"main.tex":"\\input{missing}"}))
        with self.assertRaises(ValueError):safe_tex(make({"main.tex":"\\input{other}","other.tex":"\\input{main}"}))


if __name__=="__main__":unittest.main()
