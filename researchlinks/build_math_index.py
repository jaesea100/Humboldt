"""Build a traceable BGE passage index from ingested mathematical units."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from embed_query import MODEL,REVISION
from fresh_index import model_files
from document_units import Document,Unit
from fresh_index import digest_file
from passages import chunk_unit


def load_passages(path: Path,tokenizer,*,max_tokens=480,overlap_tokens=32):
    passages=[];seen_documents=set();seen_units=set()
    for number,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip():continue
        row=json.loads(line)
        if row.get("schema_version")!=1:raise ValueError(f"Unsupported schema on line {number}")
        raw_document=dict(row["document"]);raw_document["authors"]=tuple(raw_document["authors"])
        document=Document(**raw_document);identity=(document.document_id,document.version)
        if identity in seen_documents:raise ValueError(f"Duplicate document/version on line {number}")
        seen_documents.add(identity)
        for raw in row["units"]:
            unit=Unit(**raw)
            if unit.unit_id in seen_units:raise ValueError("Duplicate unit ID")
            if unit.document_id!=document.document_id or unit.document_version!=document.version or unit.source_sha256!=document.source_sha256:
                raise ValueError("Unit provenance differs from document")
            seen_units.add(unit.unit_id)
            passages.extend(chunk_unit(unit,tokenizer,max_tokens=max_tokens,overlap_tokens=overlap_tokens,
                document_title=document.title,document_authors=document.authors,
                source_url=document.source_url,license=document.license,document_field=document.field))
    if not passages:raise ValueError("No passages")
    return passages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path);parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--passages",required=True,type=Path);parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--reuse-index",type=Path);parser.add_argument("--reuse-passages",type=Path)
    parser.add_argument("--checkpoint-dir",type=Path)
    args=parser.parse_args()
    if args.output.exists() or args.passages.exists():raise FileExistsError("Refusing to overwrite index artifacts")
    if bool(args.reuse_index)!=bool(args.reuse_passages):raise ValueError("Both reuse index and passage paths are required")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    from sentence_transformers import SentenceTransformer
    if not torch.backends.mps.is_available():raise RuntimeError("MPS unavailable; no silent fallback")
    source_hash=digest_file(args.input);files=model_files(MODEL)
    model=SentenceTransformer(str(MODEL),device="mps",local_files_only=True)
    passages=load_passages(args.input,model.tokenizer,max_tokens=min(480,model.max_seq_length))
    vectors=np.empty((len(passages),1024),dtype=np.float32)
    reused=set()
    if args.reuse_index:
        from math_search import MathIndex
        previous=MathIndex(args.reuse_index,args.reuse_passages)
        if (previous.metadata.get("model")!="BAAI/bge-large-en-v1.5" or previous.metadata.get("revision")!=REVISION
                or previous.metadata.get("model_files_sha256")!=files):raise ValueError("Reuse encoder differs from build")
        lookup={pid:i for i,pid in enumerate(previous.ids)}
        for i,passage in enumerate(passages):
            old=lookup.get(passage.passage_id)
            if old is None:continue
            record=previous.passages[old]
            if any(record.get(name)!=getattr(passage,name) for name in ("text","source_sha256","unit_id","document_id","source_char_start","source_char_end")):
                raise ValueError("Existing passage identity differs from source")
            vectors[i]=previous.vectors[old];reused.add(i)
        print(f"Reused {len(reused)}/{len(passages)} passage vectors",flush=True)
    pending=[i for i in range(len(passages)) if i not in reused]
    if args.checkpoint_dir:args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(pending),128):
        positions=pending[start:start+128];texts=[passages[i].text for i in positions]
        signature=hashlib.sha256(json.dumps([REVISION,files,[passages[i].passage_id for i in positions]],sort_keys=True).encode()).hexdigest()
        path=args.checkpoint_dir/f"{signature}.npy" if args.checkpoint_dir else None
        if path is not None and path.exists():
            batch=np.load(path,allow_pickle=False)
        else:
            batch=np.asarray(model.encode(texts,batch_size=args.batch_size,normalize_embeddings=True,
                        show_progress_bar=False,convert_to_numpy=True),dtype=np.float32)
        if batch.shape!=(len(positions),1024) or not np.isfinite(batch).all() or not np.allclose(np.linalg.norm(batch,axis=1),1,atol=1e-4):
            raise ValueError("Invalid passage checkpoint")
        if path is not None and not path.exists():
            temp=path.with_suffix(".tmp.npy");np.save(temp,batch,allow_pickle=False);os.replace(temp,path)
        vectors[positions]=batch
        print(f"Encoded {min(start+len(positions),len(pending))}/{len(pending)} new passage vectors",flush=True)
    if vectors.shape!=(len(passages),1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError("Invalid passage vectors")
    if digest_file(args.input)!=source_hash or model_files(MODEL)!=files:raise RuntimeError("Source or model changed during build")
    metadata={"format":1,"unit_schema":1,"model":"BAAI/bge-large-en-v1.5","revision":REVISION,
              "source_sha256":source_hash,"count":len(passages),"dimension":1024,"normalized":True,
              "max_tokens":min(480,model.max_seq_length),"overlap_tokens":32,
              "model_files_sha256":files}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.passages.parent.mkdir(parents=True,exist_ok=True)
    index_tmp=args.output.with_name(args.output.name+".tmp")
    passage_tmp=args.passages.with_name(args.passages.name+".tmp")
    with passage_tmp.open("x",encoding="utf-8") as f:
        for passage in passages:f.write(json.dumps(asdict(passage),ensure_ascii=False,separators=(",",":"))+"\n")
        f.flush();os.fsync(f.fileno())
    metadata["passages_sha256"]=digest_file(passage_tmp)
    with index_tmp.open("xb") as f:
        np.savez_compressed(f,ids=np.asarray([p.passage_id for p in passages]),vectors=vectors,
                            metadata=json.dumps(metadata,sort_keys=True))
        f.flush();os.fsync(f.fileno())
    os.replace(index_tmp,args.output);os.replace(passage_tmp,args.passages)
    print(json.dumps({"passages":len(passages),"source_sha256":source_hash,
                      "index":str(args.output),"metadata":str(args.passages)},indent=2))


if __name__=="__main__":main()
