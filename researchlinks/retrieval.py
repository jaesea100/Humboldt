"""Retrieval backends for local reference search and scalable serving."""
import math
import re
from urllib.parse import quote

import numpy as np


class QdrantBackend:
    """Minimal Qdrant Query API adapter with strict corpus/revision validation."""
    def __init__(self,url: str,collection: str,index_revision: str,known_ids,*,source_sha256: str,
                 api_key: str | None = None,
                 timeout_seconds: float = 10,client=None):
        if not re.fullmatch(r"https?://[^\s/]+(?::\d+)?(?:/[^\s]*)?",url.rstrip("/")):
            raise ValueError("Qdrant URL must be HTTP(S)")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}",collection):raise ValueError("Invalid collection")
        if not index_revision:raise ValueError("Index revision required")
        if not re.fullmatch(r"[0-9a-f]{64}",source_sha256):raise ValueError("Corpus source SHA256 required")
        if not 1 <= timeout_seconds <= 120:raise ValueError("Invalid Qdrant timeout")
        self.url=url.rstrip("/");self.collection=collection;self.index_revision=index_revision
        self.source_sha256=source_sha256
        self.known_ids=frozenset(known_ids)
        if client is None:
            import httpx
            headers={"api-key":api_key} if api_key else {}
            client=httpx.Client(timeout=timeout_seconds,headers=headers)
        self.client=client

    def query(self,vector,scope="all",source_field=None,exclude=(),limit=20):
        vector=np.asarray(vector,dtype=np.float32)
        if vector.shape != (1024,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1,atol=1e-4):
            raise ValueError("Qdrant query must be a normalized 1024-vector")
        if scope not in ("all","cross") or not 1 <= limit <= 100:raise ValueError("Invalid query")
        if scope == "cross" and not source_field:raise ValueError("Cross-field search requires source field")
        excluded=sorted(set(exclude))
        must=[{"key":"index_revision","match":{"value":self.index_revision}},
              {"key":"source_sha256","match":{"value":self.source_sha256}}]
        must_not=[]
        if scope == "cross":
            must.append({"key":"has_field","match":{"value":True}})
            must_not.append({"key":"field","match":{"value":source_field}})
        if excluded:must_not.append({"key":"paper_id","match":{"any":excluded}})
        body={"query":vector.tolist(),"limit":limit,"with_payload":["paper_id","index_revision","source_sha256"],
              "with_vector":False,"filter":{"must":must,"must_not":must_not}}
        response=self.client.post(f"{self.url}/collections/{quote(self.collection,safe='')}/points/query",json=body)
        response.raise_for_status();payload=response.json()
        points=payload.get("result",{}).get("points")
        if not isinstance(points,list) or len(points)>limit:raise RuntimeError("Invalid Qdrant response")
        output=[];seen=set()
        for point in points:
            paper=(point.get("payload") or {}).get("paper_id");revision=(point.get("payload") or {}).get("index_revision")
            score=point.get("score")
            if (paper not in self.known_ids or revision != self.index_revision
                    or (point.get("payload") or {}).get("source_sha256") != self.source_sha256):
                raise RuntimeError("Qdrant returned an unknown or stale point")
            if paper in seen or paper in excluded:raise RuntimeError("Qdrant returned duplicate or excluded point")
            if not isinstance(score,(int,float)) or not math.isfinite(score):raise RuntimeError("Invalid Qdrant score")
            seen.add(paper);output.append((paper,float(score)))
        return output
