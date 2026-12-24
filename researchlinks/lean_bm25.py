"""Unicode- and namespace-aware BM25 for Lean declarations."""
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from fresh_index import digest_file
from lean_search import top_positive


TOKEN = re.compile(r"[\w'₀-₉]+(?:\.[\w'₀-₉]+)*|[^\w\s]", re.UNICODE)
K1, B = 1.2, 0.75


def tokens(text):
    for token in TOKEN.findall(text):
        yield token
        # Qualified Lean names carry useful information both as complete names
        # and as components that may occur unqualified in a proof state.
        if "." in token and len(token) > 1:
            yield from token.split(".")


def build(corpus_path: Path, output: Path, *, source: str, license_id: str):
    if output.exists():raise FileExistsError(output)
    source_hash=digest_file(corpus_path)
    with corpus_path.open(encoding="utf-8") as f:records=list(map(json.loads,f))
    ids=[r["_id"] for r in records]
    if not ids or len(ids)!=len(set(ids)):raise ValueError("Invalid declaration IDs")
    vectorizer=CountVectorizer(analyzer=tokens,dtype=np.int32)
    counts=vectorizer.fit_transform(r["text"] for r in records).tocsr()
    lengths=np.asarray(counts.sum(axis=1)).ravel()
    df=np.bincount(counts.indices,minlength=counts.shape[1])
    idf=np.log1p((len(ids)-df+0.5)/(df+0.5))
    norm=K1*(1-B+B*lengths/lengths.mean())
    row_norm=np.repeat(norm,np.diff(counts.indptr))
    tf=counts.data.astype(np.float64)
    weights=(idf[counts.indices]*tf*(K1+1)/(tf+row_norm)).astype(np.float32)
    matrix=sparse.csr_matrix((weights,counts.indices,counts.indptr),shape=counts.shape).tocsc()
    if digest_file(corpus_path)!=source_hash:raise ValueError("Corpus changed during build")
    output.mkdir(parents=True,exist_ok=False)
    sparse.save_npz(output/"matrix.npz",matrix)
    vocabulary={term:int(index) for term,index in vectorizer.vocabulary_.items()}
    with (output/"vocabulary.json").open("x",encoding="utf-8") as f:json.dump(vocabulary,f,ensure_ascii=False)
    meta={"format":1,"method":"lean_token_bm25_v1","source":source,"license":license_id,
          "corpus_sha256":source_hash,"count":len(ids),"features":matrix.shape[1],"k1":K1,"b":B,
          "files":{name:digest_file(output/name) for name in ("matrix.npz","vocabulary.json")}}
    with (output/"manifest.json").open("x") as f:json.dump(meta,f,indent=2)
    return meta


class LeanBM25Index:
    def __init__(self, corpus_path: Path, index_path: Path, *, shared_corpus=None):
        self.metadata=json.loads((index_path/"manifest.json").read_text())
        if (self.metadata.get("format")!=1 or self.metadata.get("method")!="lean_token_bm25_v1"
                or self.metadata.get("k1")!=K1 or self.metadata.get("b")!=B):
            raise ValueError("Unsupported BM25 index")
        if digest_file(corpus_path)!=self.metadata["corpus_sha256"]:raise ValueError("Corpus hash mismatch")
        for name in ("matrix.npz","vocabulary.json"):
            if digest_file(index_path/name)!=self.metadata["files"][name]:raise ValueError("Index hash mismatch")
        if shared_corpus is not None:
            if any(shared_corpus.metadata[key] != self.metadata[key] for key in ("corpus_sha256","source","license")):
                raise ValueError("Shared corpus differs from BM25 index")
            self.records=shared_corpus.records
            self.ids=shared_corpus.ids
        else:
            with corpus_path.open(encoding="utf-8") as f:self.records=list(map(json.loads,f))
            self.ids=[r["_id"] for r in self.records]
        self.vocabulary=json.loads((index_path/"vocabulary.json").read_text())
        self.matrix=sparse.load_npz(index_path/"matrix.npz").tocsc()
        if (len(set(self.ids))!=len(self.ids) or len(self.ids)!=self.metadata["count"]
                or self.matrix.shape!=(len(self.ids),len(self.vocabulary))
                or sorted(self.vocabulary.values())!=list(range(len(self.vocabulary)))
                or not np.isfinite(self.matrix.data).all() or (self.matrix.data<0).any()):
            raise ValueError("Invalid BM25 index")

    def scores(self,proof_state):
        columns={self.vocabulary[t] for t in tokens(proof_state) if t in self.vocabulary}
        values=np.zeros(len(self.ids),dtype=np.float64)
        for j in columns:
            start,end=self.matrix.indptr[j:j+2]
            values[self.matrix.indices[start:end]]+=self.matrix.data[start:end]
        return values

    def query(self,proof_state,*,limit=20):
        if not proof_state.strip() or not 1<=limit<=100:raise ValueError("Invalid proof state or limit")
        scores=self.scores(proof_state)
        order=top_positive(scores,self.ids,limit)
        return [(self.records[i],float(scores[i])) for i in order]


class LeanFusionIndex:
    """Fixed RRF over the first 1000 positive-scoring hits per lexical method."""
    def __init__(self,character_index,bm25_index):
        if (character_index.ids!=bm25_index.ids or character_index.metadata["corpus_sha256"]!=bm25_index.metadata["corpus_sha256"]
                or character_index.metadata["source"]!=bm25_index.metadata["source"]):
            raise ValueError("Cannot fuse different Lean corpora")
        self.character=character_index;self.bm25=bm25_index
        self.ids=character_index.ids;self.records=character_index.records
        self.metadata=character_index.metadata | {"method":"lean_lexical_rrf_v1","rrf_constant":60,"per_method_depth":1000,
                                                  "component_methods":[character_index.metadata["method"],bm25_index.metadata["method"]]}

    def component_scores(self, proof_state):
        char_scores=(self.character.matrix @ self.character.vectorizer.transform([proof_state]).T).toarray().ravel()
        return (char_scores,self.bm25.scores(proof_state))

    def query(self,proof_state,*,limit=20):
        if not proof_state.strip() or not 1<=limit<=100:raise ValueError("Invalid proof state or limit")
        fused=np.zeros(len(self.ids))
        for scores in self.component_scores(proof_state):
            order=top_positive(scores,self.ids,1000)
            fused[order]+=1/(60+np.arange(1,len(order)+1))
        order=top_positive(fused,self.ids,limit)
        return [(self.records[i],float(fused[i])) for i in order]


class LeanStatementFusionIndex(LeanFusionIndex):
    """Three frozen statement retrieval lists, including a goal-only query."""
    def __init__(self,character_index,bm25_index):
        super().__init__(character_index,bm25_index)
        self.metadata.update(method="lean_statement_three_list_rrf_v1",
                             component_methods=["char_tfidf_3_5","lean_token_bm25_v1","goal_char_tfidf_3_5"])

    def component_scores(self, proof_state):
        goal=proof_state.partition("⊢")[2].strip() or proof_state
        goal_scores=(self.character.matrix @ self.character.vectorizer.transform([goal]).T).toarray().ravel()
        return (*super().component_scores(proof_state),goal_scores)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--source",required=True);parser.add_argument("--license",required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.corpus,args.output,source=args.source,license_id=args.license),indent=2))
