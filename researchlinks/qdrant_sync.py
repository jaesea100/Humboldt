"""Idempotently publish the verified local embedding snapshot to Qdrant."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
import uuid

from app_v2 import CORPUS_PATH, INDEX_PATH, RAW
from fresh_index import load_index


def point_id(paper_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL,"researchlinks:paper:"+paper_id))


def request(client,method,url,**kwargs):
    response=client.request(method,url,**kwargs)
    if response.status_code >= 400:raise RuntimeError(f"Qdrant {method} failed with HTTP {response.status_code}")
    return response.json() if response.content else {}


def sync(url,collection,client,*,batch_size=64):
    ids,vectors,meta=load_index(INDEX_PATH,CORPUS_PATH)
    fields=json.loads((RAW/"humboldt_crossfield_labels.json").read_text(encoding="utf-8"))["fields"]
    return publish(url,collection,client,ids,vectors,meta,fields,batch_size=batch_size)


def publish(url,collection,client,ids,vectors,meta,fields,*,batch_size=64):
    if not 1 <= batch_size <= 256:raise ValueError("batch_size must be 1-256")
    if len(ids) != len(vectors) or len(set(ids)) != len(ids):raise ValueError("Invalid snapshot rows")
    root=f"{url.rstrip('/')}/collections/{quote(collection,safe='')}"
    existing=client.get(root)
    if existing.status_code == 404:
        request(client,"PUT",root,json={"vectors":{"size":1024,"distance":"Cosine"},"on_disk_payload":True})
    elif existing.status_code >= 400:
        raise RuntimeError(f"Qdrant collection check failed with HTTP {existing.status_code}")
    else:
        config=existing.json().get("result",{}).get("config",{}).get("params",{}).get("vectors",{})
        if config.get("size") != 1024 or str(config.get("distance","")).lower() != "cosine":
            raise RuntimeError("Existing Qdrant collection has incompatible vector configuration")
    for name,schema in (("paper_id","keyword"),("field","keyword"),("index_revision","keyword"),("source_sha256","keyword"),("has_field","bool")):
        request(client,"PUT",root+"/index",params={"wait":"true"},
                json={"field_name":name,"field_schema":schema})
    for start in range(0,len(ids),batch_size):
        points=[]
        for paper_id,vector in zip(ids[start:start+batch_size],vectors[start:start+batch_size]):
            field=fields.get(paper_id)
            points.append({"id":point_id(paper_id),"vector":vector.tolist(),"payload":{
                "paper_id":paper_id,"field":field,"has_field":bool(field),
                "index_revision":meta["revision"],"source_sha256":meta["source_sha256"]}})
        request(client,"PUT",root+"/points",params={"wait":"true"},json={"points":points})
        print(f"Qdrant {min(start+batch_size,len(ids))}/{len(ids)}",flush=True)
    counted=request(client,"POST",root+"/points/count",json={"exact":True,"filter":{"must":[
        {"key":"index_revision","match":{"value":meta["revision"]}},
        {"key":"source_sha256","match":{"value":meta["source_sha256"]}},
    ]}}).get("result",{}).get("count")
    if counted != len(ids):raise RuntimeError(f"Qdrant verification count {counted!r} != {len(ids)}")
    return {"collection":collection,"count":counted,"revision":meta["revision"],
            "source_sha256":meta["source_sha256"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default=os.environ.get("RESEARCHLINKS_QDRANT_URL"))
    parser.add_argument("--collection",default=os.environ.get("RESEARCHLINKS_QDRANT_COLLECTION"))
    parser.add_argument("--batch-size",type=int,default=64)
    args=parser.parse_args()
    if not args.url or not args.collection:raise SystemExit("Qdrant URL and collection are required")
    import httpx
    headers={"api-key":os.environ["QDRANT_API_KEY"]} if os.environ.get("QDRANT_API_KEY") else {}
    with httpx.Client(timeout=60,headers=headers) as client:
        print(json.dumps(sync(args.url,args.collection,client,batch_size=args.batch_size),indent=2))


if __name__=="__main__":main()
