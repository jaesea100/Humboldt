"""Load and exactly search a provenance-checked mathematical passage index."""
import json
from pathlib import Path

import numpy as np

from fresh_index import digest_file


class MathIndex:
    def __init__(self,index_path: Path,passages_path: Path):
        with np.load(index_path,allow_pickle=False) as z:
            self.ids=[str(x) for x in z["ids"].tolist()]
            self.vectors=np.asarray(z["vectors"],dtype=np.float32)
            self.metadata=json.loads(z["metadata"].item())
        self._lexical=None
        self.passages=[json.loads(line) for line in Path(passages_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if self.metadata.get("format")!=1 or self.metadata.get("unit_schema")!=1:
            raise ValueError("Unsupported mathematical index")
        if digest_file(passages_path)!=self.metadata.get("passages_sha256"):
            raise ValueError("Passage metadata changed since index build")
        if self.ids!=[row.get("passage_id") for row in self.passages] or len(set(self.ids))!=len(self.ids):
            raise ValueError("Passage IDs do not match index")
        if self.vectors.shape!=(len(self.ids),1024) or not np.isfinite(self.vectors).all() or not np.allclose(np.linalg.norm(self.vectors,axis=1),1,atol=1e-4):
            raise ValueError("Invalid mathematical vectors")
        for row in self.passages:
            if not all(row.get(k) for k in ("document_id","document_version","document_title","document_authors","source_url","license","source_sha256")):
                raise ValueError("Mathematical passage lacks provenance")

    def query(self,vector,*,limit=20,kinds=(),fields=()):
        vector=np.asarray(vector,dtype=np.float32)
        if vector.shape!=(1024,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1,atol=1e-4):
            raise ValueError("Invalid mathematical query vector")
        if not 1<=limit<=100:raise ValueError("Invalid result limit")
        allowed=set(kinds)
        if allowed and not allowed.issubset({"section","definition","theorem","lemma","proposition","corollary","proof","example","counterexample","assumption","remark","algorithm","protocol","invariant"}):
            raise ValueError("Invalid mathematical unit kind")
        scores=self.vectors@vector
        def eligible_field(row):
            if not fields:return True
            field=row.get("document_field") or ""
            return any(field.startswith(f[:-1]) if f.endswith(".*") else field==f for f in fields)
        eligible=[i for i,row in enumerate(self.passages) if (not allowed or row["kind"] in allowed) and eligible_field(row)]
        eligible.sort(key=lambda i:(-float(scores[i]),self.ids[i]))
        return [(self.passages[i],float(scores[i])) for i in eligible[:limit]]

    def solver_candidates(self, vector, problem, *, limit=30, kinds=(), fields=()):
        """Union dense and title-weighted lexical search for selective solver context."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        if self._lexical is None:
            vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True,
                max_features=100000,dtype=np.float32)
            descriptions=[(p.get("document_title") or "")+" "+(p.get("document_title") or "")+" "+p["text"] for p in self.passages]
            matrix=vectorizer.fit_transform(descriptions)
            self._lexical=(vectorizer,matrix)
        vectorizer,matrix=self._lexical
        dense=self.query(vector,limit=limit,kinds=kinds,fields=fields)
        scores=(matrix @ vectorizer.transform([problem]).T).toarray().ravel()
        def eligible(p):
            return (not kinds or p["kind"] in kinds) and (not fields or any(
                (p.get("document_field") or "").startswith(f[:-1]) if f.endswith(".*") else p.get("document_field")==f for f in fields))
        order=sorted((i for i,p in enumerate(self.passages) if scores[i]>0 and eligible(p)),key=lambda i:(-float(scores[i]),self.ids[i]))[:limit]
        union={p["passage_id"]:p for p,_ in dense}
        for i in order:union.setdefault(self.ids[i],self.passages[i])
        return list(union.values())
