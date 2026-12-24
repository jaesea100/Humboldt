"""Prepare a permissively licensed arXiv TeX source for mathematical ingestion."""
import argparse
import hashlib
import gzip
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import tarfile
import xml.etree.ElementTree as ET


OAI="http://www.openarchives.org/OAI/2.0/"
ARXIV="http://arxiv.org/OAI/arXiv/"
ALLOWED_LICENSES={
    "http://creativecommons.org/licenses/by/4.0/":"CC-BY-4.0",
    "https://creativecommons.org/licenses/by/4.0/":"CC-BY-4.0",
    "http://creativecommons.org/licenses/by-sa/4.0/":"CC-BY-SA-4.0",
    "https://creativecommons.org/licenses/by-sa/4.0/":"CC-BY-SA-4.0",
    "http://creativecommons.org/publicdomain/zero/1.0/":"CC0-1.0",
    "https://creativecommons.org/publicdomain/zero/1.0/":"CC0-1.0",
}


def sha(data: bytes) -> str:return hashlib.sha256(data).hexdigest()


def metadata_record(xml_bytes: bytes,arxiv_id: str) -> dict:
    root=ET.fromstring(xml_bytes);ns={"o":OAI,"a":ARXIV}
    for record in root.findall(".//o:record",ns):
        meta=record.find("o:metadata/a:arXiv",ns)
        if meta is None:continue
        get=lambda name:(meta.findtext("a:"+name,default="",namespaces=ns) or "").strip()
        if get("id")!=arxiv_id:continue
        license_uri=get("license")
        if license_uri not in ALLOWED_LICENSES:
            raise PermissionError(f"arXiv license is not approved for corpus redistribution: {license_uri!r}")
        authors=[]
        for author in meta.findall("a:authors/a:author",ns):
            forenames=(author.findtext("a:forenames",default="",namespaces=ns) or "").strip()
            keyname=(author.findtext("a:keyname",default="",namespaces=ns) or "").strip()
            suffix=(author.findtext("a:suffix",default="",namespaces=ns) or "").strip()
            name=" ".join(x for x in (forenames,keyname,suffix) if x)
            if name:authors.append(name)
        if not authors:raise ValueError("arXiv metadata has no authors")
        return {"document_id":"arxiv:"+arxiv_id,"title":" ".join(get("title").split()),
                "authors":authors,"source_url":f"https://arxiv.org/abs/{arxiv_id}",
                "license":ALLOWED_LICENSES[license_uri],"license_uri":license_uri,
                "version":get("updated") or get("created"),"field":get("categories").split()[0],
                "categories":get("categories").split(),"abstract":" ".join(get("abstract").split())}
    raise KeyError(f"arXiv record not found: {arxiv_id}")


INCLUDE=re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")


def safe_tex(archive_bytes: bytes) -> tuple[str,bytes,list[dict],list[str],str]:
    members=[];files={}
    try:
        archive=tarfile.open(fileobj=io.BytesIO(archive_bytes),mode="r:*")
    except tarfile.ReadError:
        # Some older arXiv source downloads are a single gzipped TeX file.
        with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes)) as stream:
            source=stream.read(20_000_001)
        if len(source)>20_000_000:raise ValueError("Single TeX source too large")
        text=source.decode("utf-8")
        if not re.search(r"\\documentclass|\\begin\s*\{document\}",text):raise ValueError("Source is not identifiable TeX")
        digest=sha(source)
        return "source.tex",source,[{"name":"source.tex","bytes":len(source),"sha256":digest}],["source.tex"],digest
    with archive:
        total=0
        for member in archive.getmembers():
            path=PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe archive member: {member.name}")
            if member.isfile():
                if member.size>20_000_000:raise ValueError("Archive member too large")
                total+=member.size
                if total>100_000_000:raise ValueError("Archive too large")
                data=archive.extractfile(member).read();files[member.name]=data
                members.append({"name":member.name,"bytes":len(data),"sha256":sha(data)})
    top=[]
    if "00README.json" in files:
        readme=json.loads(files["00README.json"])
        top=[x["filename"] for x in readme.get("sources",[]) if x.get("usage")=="toplevel"]
    if not top:
        candidates=[name for name in files if name.lower().endswith(".tex")]
        top=candidates if len(candidates)==1 else [name for name in candidates
            if re.search(rb"\\documentclass(?:\s*\[|\s*\{)",files[name]) and
               re.search(rb"\\begin\s*\{document\}",files[name])]
    if len(top)!=1 or top[0] not in files:raise ValueError("Archive must identify exactly one TeX top-level source")
    included=[]
    def expand(name,stack=()):
        if name in stack:raise ValueError("Cyclic TeX include: "+" -> ".join(stack+(name,)))
        if len(stack)>=20:raise ValueError("TeX include nesting too deep")
        try:text=files[name].decode("utf-8")
        except KeyError as exc:raise ValueError(f"Missing TeX include: {name}") from exc
        except UnicodeDecodeError as exc:raise ValueError(f"TeX source is not UTF-8: {name}") from exc
        if name not in included:included.append(name)
        def replace(match):
            line=text[text.rfind("\n",0,match.start())+1:match.start()]
            percent=line.rfind("%")
            if percent>=0 and (percent==0 or line[percent-1]!="\\"):return match.group(0)
            target=match.group(1).strip()
            target_path=PurePosixPath(name).parent/PurePosixPath(target)
            if target_path.is_absolute() or ".." in target_path.parts:raise ValueError("Unsafe TeX include path")
            target_name=str(target_path)
            if target_name not in files and not target_name.lower().endswith(".tex"):
                target_name+=".tex"
            expanded=expand(target_name,stack+(name,))
            return f"\n% BEGIN INCLUDED FILE: {target_name}\n{expanded}\n% END INCLUDED FILE: {target_name}\n"
        return INCLUDE.sub(replace,text)
    assembled=expand(top[0]).encode("utf-8")
    return top[0],assembled,sorted(members,key=lambda x:x["name"]),included,sha(files[top[0]])


def prepare(metadata_path: Path,archive_path: Path,arxiv_id: str,output: Path,manifest: Path):
    if output.exists() or manifest.exists():raise FileExistsError("Refusing to overwrite arXiv artifacts")
    xml_bytes=metadata_path.read_bytes();archive_bytes=archive_path.read_bytes()
    metadata=metadata_record(xml_bytes,arxiv_id);top_name,tex,members,included,top_hash=safe_tex(archive_bytes)
    row={k:metadata[k] for k in ("document_id","title","authors","source_url","license","version","field")}
    row["source"]=tex.decode("utf-8")
    audit={"schema_version":1,"arxiv_id":arxiv_id,"metadata_source":"https://oaipmh.arxiv.org/oai",
           "source_download":f"https://export.arxiv.org/e-print/{arxiv_id}",
           "oai_response_sha256":sha(xml_bytes),"archive_sha256":sha(archive_bytes),
           "top_level":top_name,"top_level_sha256":top_hash,"assembled_source_sha256":sha(tex),
           "included_tex":included,"license_uri":metadata["license_uri"],
           "license":metadata["license"],"authors":metadata["authors"],"categories":metadata["categories"],
           "members":members}
    output.parent.mkdir(parents=True,exist_ok=True);manifest.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((output,json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n"),
                       (manifest,json.dumps(audit,ensure_ascii=False,indent=2)+"\n")):
        temp=path.with_name(path.name+".tmp")
        with temp.open("x",encoding="utf-8") as f:f.write(value);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",required=True,type=Path);parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--id",required=True);parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--manifest",required=True,type=Path);args=parser.parse_args()
    print(json.dumps(prepare(args.metadata,args.archive,args.id,args.output,args.manifest),indent=2))


if __name__=="__main__":main()
