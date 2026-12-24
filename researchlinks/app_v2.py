"""Local exploratory paper discovery over a verified rebuilt index."""
import hashlib, hmac, json, os, re, sys, time, uuid
from pathlib import Path
from typing import Literal, Optional
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from fresh_index import load_index
from embed_query import QueryEncoder, QueryTooLong, MODEL, RETRIEVAL_PREFIX
from token_limits import TokenCounter
from rank_abstracts import rank
from representation import evidence_pass
from reranking import validate_decision

ROOT = Path(__file__).parent
RAW = Path.home() / "Developer/Mercury/raw"
CORPUS_PATH = RAW / "humboldt_corpus.jsonl"
INDEX_PATH = ROOT / "data/humboldt_abstract_index.npz"

PUBLISHER_TEXT = re.compile(
    r"search for other works by this author|author and article information|"
    r"share icon share|download citation file|toolbar search|PDFBibTexSections", re.I
)


class AbstractRequest(BaseModel):
    abstract: str = Field(min_length=25, max_length=5000)
    scope: Literal["all", "cross"] = "all"
    source_field: Optional[str] = None
    hide_publisher_text: bool = False
    ranking: Literal["embedding", "llm"] = "embedding"

class DiscoveryRequest(BaseModel):
    problem: str = Field(min_length=10, max_length=5000)
    context: Optional[str] = Field(default=None, max_length=5000)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    failed_approaches: list[str] = Field(default_factory=list, max_length=20)
    scope: Literal["all", "cross"] = "all"
    source_field: Optional[str] = None
    ranking: Literal["embedding", "llm"] = "llm"
    top_k: int = Field(default=20, ge=1, le=20)
    hide_publisher_text: bool = False

class MathDiscoveryRequest(BaseModel):
    problem: str = Field(min_length=10,max_length=5000)
    context: Optional[str] = Field(default=None,max_length=5000)
    constraints: list[str] = Field(default_factory=list,max_length=20)
    failed_approaches: list[str] = Field(default_factory=list,max_length=20)
    kinds: list[Literal["section","definition","theorem","lemma","proposition","corollary","proof",
                        "example","counterexample","assumption","remark","algorithm","protocol","invariant"]] = Field(default_factory=list)
    ranking: Literal["embedding","llm"] = "llm"
    top_k: int = Field(default=20,ge=1,le=20)

class FrontierDiscoveryRequest(MathDiscoveryRequest):
    target_discipline: Literal["mathematics","computer_science"]
    donor_top_k: int = Field(default=10,ge=1,le=20)
    hide_publisher_text: bool = True
    solver_context: bool = False

class LeanDiscoveryRequest(BaseModel):
    proof_state: str = Field(min_length=1,max_length=20000)
    retrieval_method: Literal["char_tfidf","bm25","fusion","statement_char_tfidf","statement_bm25","statement_fusion"] = "char_tfidf"
    ranking: Literal["lexical","llm"] = "lexical"
    top_k: int = Field(default=20,ge=1,le=100)

class ExplanationRequest(BaseModel):
    problem: str = Field(min_length=10,max_length=5000)
    context: Optional[str] = Field(default=None,max_length=5000)
    constraints: list[str] = Field(default_factory=list,max_length=20)
    failed_approaches: list[str] = Field(default_factory=list,max_length=20)
    source_kind: Literal["paper","passage","lean","lean_statement"]
    source_id: str = Field(min_length=1,max_length=200)

class Feedback(BaseModel):
    source: str
    target: str
    verdict: Literal["useful", "not_useful"]

def create_app(ids, vectors, meta, corpus, fields, encoder, feedback_path=ROOT / "feedback_v2.jsonl", token_counter=None,
               reranker=None, rerank_depth=10, api_key_hashes=(), job_store=None,
               quota_store=None, daily_request_quota=0, request_log=False,retrieval_backend=None,
               math_index=None,lean_index=None,explainer=None,lean_bm25_index=None,lean_statement_index=None,lean_reranker=None,lean_statement_bm25_index=None,
               scientific_rerank_depth=None, supabase_store=None, local_solver=None, problem_router=None):
    from operations import QuotaExceeded, RequestMetrics
    app = FastAPI(title="Research Links", version="0.2")
    metrics=RequestMetrics();app.state.metrics=metrics
    lean_ranker=lean_reranker if lean_reranker is not None else reranker
    scientific_depth=rerank_depth if scientific_rerank_depth is None else scientific_rerank_depth
    if not 2 <= scientific_depth <= 50:
        raise ValueError("Scientific rerank depth must be between 2 and 50")
    scientific_ranker=reranker
    if reranker is not None and scientific_depth>20:
        from reranking import CascadeReranker
        scientific_ranker=CascadeReranker(reranker)
    if daily_request_quota and quota_store is None:raise ValueError("A quota store is required when quota is enabled")
    if not 0 <= daily_request_quota <= 10_000_000:raise ValueError("Invalid daily request quota")

    @app.middleware("http")
    async def operational_context(request,call_next):
        supplied=request.headers.get("x-request-id","")
        request_id=supplied.lower() if re.fullmatch(
            r"(?:[0-9a-fA-F]{32}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12})",
            supplied) else uuid.uuid4().hex
        started=time.monotonic()
        response=await call_next(request)
        elapsed=max(0,int((time.monotonic()-started)*1000))
        response.headers["x-request-id"]=request_id
        metrics.observe(request.method,request.url.path,response.status_code,elapsed)
        if request_log and request.url.path.startswith("/v1/"):
            print(json.dumps({"event":"http_request","request_id":request_id,"method":request.method,
                              "route":RequestMetrics.route(request.url.path),"status":response.status_code,
                              "duration_ms":elapsed},separators=(",",":")),flush=True)
        return response
    api_key_hashes=tuple(api_key_hashes)
    if any(not re.fullmatch(r"[0-9a-f]{64}",value) for value in api_key_hashes):
        raise ValueError("API keys must be lowercase SHA256 digests")

    def authorize(authorization: Optional[str] = Header(default=None)):
        if not api_key_hashes:return "local"
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401,"Missing bearer API key",headers={"WWW-Authenticate":"Bearer"})
        digest=hashlib.sha256(authorization[7:].encode()).hexdigest()
        if not any(hmac.compare_digest(digest,expected) for expected in api_key_hashes):
            raise HTTPException(401,"Invalid bearer API key",headers={"WWW-Authenticate":"Bearer"})
        return digest

    def public_job(job):
        return {k:job[k] for k in ("id","created_at","updated_at","status","attempts","error_code","response")}

    def consume_quota(owner_id):
        if not daily_request_quota:return None
        try:return quota_store.consume(owner_id,"discovery_requests",limit=daily_request_quota)
        except QuotaExceeded as exc:
            raise HTTPException(429,"Daily discovery quota exceeded",
                                headers={"Retry-After":str(exc.retry_after)})
    if supabase_store is not None and retrieval_backend is not None:
        raise ValueError("Configure one scientific retrieval backend")
    live_catalog=supabase_store.catalog() if supabase_store is not None else None
    ix = {pid: i for i, pid in enumerate(ids)}
    known_fields = live_catalog["fields"] if live_catalog is not None else sorted({fields.get(pid) for pid in ids if fields.get(pid)})
    exact = {}
    abstracts = {pid: corpus[pid]["abstract"].strip() for pid in ids}
    flagged = {pid for pid, text in abstracts.items() if PUBLISHER_TEXT.search(text)}
    for pid, text in abstracts.items():
        exact.setdefault(text, []).append(pid)

    def format_live_paper(row):
        text=row.get("abstract") or ""
        count=token_counter(text) if token_counter is not None and text.strip() else None
        return {"publisher_text":bool(PUBLISHER_TEXT.search(text)),"id":row["paper_id"],"title":row.get("title"),
                "abstract":text,"field":row.get("domain"),"evidence":evidence_pass(text)["evidence"],
                "snapshot_may_be_truncated":None,"vector_truncated":None,
                "abstract_exceeds_query_token_limit":count>meta["max_seq_length"] if count is not None else None,
                "token_limit":meta["max_seq_length"],"bibliography":{k:row.get(k) for k in (
                    "doi","year","source","journal","publisher","venue_type","venue_citedness","is_oa","oa_status","oa_url","authors")}}

    def add_live_passes(rows):
        if supabase_store is None or not rows:return
        try:
            structured=supabase_store.structured_passes([row["id"] for row in rows])
            from supabase_humboldt import ground_pass1
            for row in rows:
                row["structured_passes"]=structured[row["id"]]
                row["structured_passes"]["source_grounding"]=ground_pass1(row["structured_passes"],row["abstract"])
        except Exception as exc:
            print(f"Structured evidence unavailable: {type(exc).__name__}",flush=True)
            for row in rows:
                row["structured_passes"]={"status":"unavailable","scientific_status":"model_derived_unverified",
                                           "passes":{},"missing":None}

    def paper(pid):
        if supabase_store is not None:
            try:row=supabase_store.paper(pid)
            except Exception as exc:
                raise HTTPException(503,"Supabase paper lookup unavailable") from exc
            if row is None:raise HTTPException(404,"Paper not found")
            result=format_live_paper(row);add_live_passes([result]);return result
        if pid not in ix:
            raise HTTPException(404, "Paper not in index")
        row = corpus[pid]
        count = token_counter(row["abstract"]) if token_counter is not None else None
        return {"publisher_text": pid in flagged, "id": pid, "title": row.get("title"), "abstract": row["abstract"], "field": fields.get(pid), "evidence": evidence_pass(row["abstract"])["evidence"], "snapshot_may_be_truncated": len(row["abstract"]) >= 1500, "vector_truncated": count > meta["max_seq_length"] if count is not None else None, "token_limit": meta["max_seq_length"]}

    def abstract_provenance(pid, text=None, source_tag=None):
        if text is None:text=corpus[pid]["abstract"]
        return {"source_url":f"https://openalex.org/{pid}" if re.fullmatch(r"W\d+",pid) else None,
                "source_sha256":hashlib.sha256(text.encode()).hexdigest(),
                "corpus_sha256":meta.get("source_sha256") if supabase_store is None else None,
                "license":"CC-BY" if source_tag=="OpenAlex:Humboldt-donor-v1:CC-BY:publishedVersion" else None,
                "license_basis":"OpenAlex published-version location metadata" if source_tag=="OpenAlex:Humboldt-donor-v1:CC-BY:publishedVersion" else None}

    def retrieval_provenance():
        if supabase_store is not None:
            return {"backend":"supabase_pgvector","source":"live_humboldt","model":meta.get("model"),
                    "revision":None,"query_encoder_revision":meta.get("revision"),"vector_revision_verified":False,
                    "corpus_sha256":None,"score_kind":"cosine_similarity","rpc":supabase_store.rpc_name,
                    "server_side_scope_filter":supabase_store.filtered_rpc}
        return {"backend":"qdrant" if retrieval_backend is not None else "exact_numpy",
                "model":meta.get("model"),"revision":meta.get("revision"),
                "corpus_sha256":meta.get("source_sha256"),"score_kind":"cosine_similarity"}

    math_passages = {row["passage_id"]:row for row in getattr(math_index,"passages",[])}
    frontier_configured=math_index is not None and any((row.get("document_field") or "").startswith(("math.","cs.")) for row in math_passages.values())
    lean_retrievers={}
    if lean_index is not None:lean_retrievers["char_tfidf"]=lean_index
    if lean_bm25_index is not None:lean_retrievers["bm25"]=lean_bm25_index
    if lean_index is not None and lean_bm25_index is not None:
        from lean_bm25 import LeanFusionIndex
        lean_retrievers["fusion"]=LeanFusionIndex(lean_index,lean_bm25_index)
    if lean_statement_index is not None:lean_retrievers["statement_char_tfidf"]=lean_statement_index
    if lean_statement_bm25_index is not None:
        lean_retrievers["statement_bm25"]=lean_statement_bm25_index
    if lean_statement_index is not None and lean_statement_bm25_index is not None:
        from lean_bm25 import LeanStatementFusionIndex
        lean_retrievers["statement_fusion"]=LeanStatementFusionIndex(lean_statement_index,lean_statement_bm25_index)
    statement_source=lean_statement_index if lean_statement_index is not None else lean_statement_bm25_index
    lean_source=lean_index if lean_index is not None else lean_bm25_index
    lean_records = {row["_id"]:row for row in getattr(lean_source,"records",[])}
    lean_statements = {row["_id"]:row for row in getattr(statement_source,"records",[])}
    lean_capability_source=lean_source if lean_source is not None else statement_source

    if not 2 <= rerank_depth <= 20:
        raise ValueError("rerank_depth must be between 2 and 20")

    def results(query_vector, query_text, scope, source_field, excluded, hide_publisher_text, ranking, limit=20, exclude_abstract=None):
        candidate_limit = max(limit, scientific_depth) if ranking == "llm" and scientific_ranker is not None else limit
        if hide_publisher_text:
            excluded = flagged.union(excluded)
        retrieval_details={}
        try:
            if supabase_store is not None:
                live=supabase_store.search_candidates(query_vector,scope=scope,source_field=source_field,
                    exclude=excluded,exclude_abstract=exclude_abstract,hide_pattern=PUBLISHER_TEXT if hide_publisher_text else None,
                    limit=candidate_limit)
                rows=[format_live_paper(record)|{"provenance":abstract_provenance(record["paper_id"],record["abstract"],record.get("source")),
                      "similarity":round(score,4),"retrieval_score":round(score,4),"retrieval_rank":i,"final_rank":i}
                      for i,(record,score) in enumerate(live.rows,1)]
                retrieval_details={"candidate_limit":candidate_limit,"candidate_count":len(rows),
                                  "rpc_results_examined":live.examined,"rpc_calls":live.rpc_calls,
                                  "rpc_limit_reached":live.limited,"exhausted":live.exhausted}
            elif retrieval_backend is None:
                pairs=rank(ids,vectors,query_vector,fields,scope,source_field,excluded,limit=candidate_limit,
                           group_by_id=abstracts)
            else:
                raw=retrieval_backend.query(query_vector,scope,source_field,excluded,limit=min(100,candidate_limit*4))
                seen=set();pairs=[]
                for pid,score in raw:
                    if pid in excluded or pid not in abstracts or (scope=="cross" and (not fields.get(pid) or fields[pid]==source_field)):
                        raise RuntimeError("Retrieval backend returned an ineligible candidate")
                    if abstracts[pid] in seen:continue
                    seen.add(abstracts[pid]);pairs.append((pid,score))
                    if len(pairs)==candidate_limit:break
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except Exception as exc:
            if retrieval_backend is None and supabase_store is None:raise
            print(f"Retrieval backend unavailable: {type(exc).__name__}",flush=True)
            raise HTTPException(503,"Retrieval backend unavailable")
        if supabase_store is None:
            rows=[paper(pid) | {"provenance":abstract_provenance(pid),"similarity":round(score,4),"retrieval_score":round(score,4),
                                "retrieval_rank":i,"final_rank":i}
                  for i,(pid,score) in enumerate(pairs,1)]
        provenance={"requested":ranking,"applied":"embedding","status":"not_requested",
                    "candidate_depth":0,"model":None,"prompt_version":None,"cache_hit":False}
        if ranking == "llm":
            depth=min(scientific_depth,len(rows))
            provenance.update(status="unavailable",candidate_depth=depth)
            if scientific_ranker is not None and depth >= 2:
                candidates=[{k:row[k] for k in ("id","title","abstract")} for row in rows[:depth]]
                try:
                    decision=scientific_ranker.rerank(query_text,candidates)
                    validate_decision(decision,candidates)
                    by_id={row["id"]:row for row in rows[:depth]}
                    rows=[by_id[pid] for pid in decision.ordered_ids]+rows[depth:]
                    for i,row in enumerate(rows,1):row["final_rank"]=i
                    provenance.update(applied="llm",status="ok",model=decision.model,
                                      prompt_version=decision.prompt_version,cache_hit=decision.cache_hit,
                                      request_id=decision.request_id,input_tokens=decision.input_tokens,
                                      output_tokens=decision.output_tokens,
                                      strategy=decision.strategy,stage_count=decision.stage_count,
                                      provider_calls=decision.provider_calls if decision.provider_calls is not None else int(not decision.cache_hit),
                                      stage_request_ids=list(decision.stage_request_ids),
                                      provider_input_tokens=decision.provider_input_tokens if decision.provider_calls is not None else (0 if decision.cache_hit else decision.input_tokens),
                                      provider_output_tokens=decision.provider_output_tokens if decision.provider_calls is not None else (0 if decision.cache_hit else decision.output_tokens))
                except Exception as exc:
                    provenance.update(status="fallback",error=type(exc).__name__)
                    from deepseek_transport import DeepSeekRejected
                    from reranking import CascadeRerankError
                    if isinstance(exc,DeepSeekRejected):
                        provenance.update(provider_status=exc.status_code,provider_error=exc.reason,retry_after_seconds=exc.retry_after)
                    if isinstance(exc,CascadeRerankError):
                        provenance.update(strategy="cascade10x4-v1",failed_stage=len(exc.completed)+1,
                                          completed_stages=len(exc.completed),usage_complete=False,
                                          completed_provider_calls=sum(not stage.cache_hit for stage in exc.completed),
                                          provider_error=exc.provider_reason or exc.cause_type,
                                          provider_status=exc.provider_status,retry_after_seconds=exc.retry_after)
        selected=rows[:limit]
        add_live_passes(selected)
        return selected,provenance,retrieval_details

    @app.get("/")
    def home():
        return FileResponse(ROOT / "index_v2.html")

    @app.get("/api/status")
    def status(_auth: str = Depends(authorize)):
        return {"papers": live_catalog["papers"] if live_catalog else len(ids), "source": "Live Supabase Humboldt corpus" if live_catalog else "Local Humboldt corpus", "encoder": meta["model"], "max_tokens": meta["max_seq_length"], "note": "Abstract similarity is exploratory, not proof of a mechanism match."}

    @app.get("/api/fields")
    def field_list(_auth: str = Depends(authorize)):
        return known_fields

    @app.get("/api/search")
    def search(q: str = Query(min_length=2, max_length=200), _auth: str = Depends(authorize)):
        if supabase_store is not None:
            try:rows=[format_live_paper(row) for row in supabase_store.lexical_search(q)]
            except Exception as exc:raise HTTPException(503,"Supabase paper search unavailable") from exc
            add_live_passes(rows);return rows
        terms = re.findall(r"\w+", q.lower())
        if not terms:
            return []
        hits = []
        for pid in ids:
            row = corpus[pid]
            title = (row.get("title") or "").lower()
            body = row["abstract"].lower()
            if all(t in title or t in body or t in pid.lower() for t in terms):
                hits.append((sum(4 * (t in title) + (t in body) + 8 * (t == pid.lower()) for t in terms), pid))
        hits.sort(key=lambda item: (-item[0], corpus[item[1]].get("title") or ""))
        return [paper(pid) for _, pid in hits[:25]]

    @app.get("/api/paper/{pid}")
    def get_paper(pid: str, _auth: str = Depends(authorize)):
        return paper(pid)

    @app.get("/api/connections/{pid}")
    def connections(pid: str, scope: Literal["all", "cross"] = "cross", hide_publisher_text: bool = False,
                    ranking: Literal["embedding", "llm"] = "embedding", _auth: str = Depends(authorize)):
        source = paper(pid)
        if scope == "cross" and not source["field"]:
            raise HTTPException(422, "No source field label; use all fields")
        consume_quota(_auth)
        if supabase_store is not None:
            try:vector=supabase_store.stored_vector(pid)
            except Exception as exc:raise HTTPException(503,"Supabase source vector unavailable") from exc
            if vector is None:raise HTTPException(422,"Source paper has no stored abstract embedding")
            excluded=[pid];text=source["abstract"]
        else:
            excluded=exact[abstracts[pid]];vector=vectors[ix[pid]];text=abstracts[pid]
        found,provenance,details=results(vector,text,scope,source["field"],excluded,hide_publisher_text,ranking,
                                        exclude_abstract=text.strip() if supabase_store is not None else None)
        return {"source":source,"scope":scope,"excluded_exact":None if supabase_store is not None else len(excluded)-1,
                "retrieval":retrieval_provenance()|details,"ranking":provenance,"results":found}

    @app.post("/api/abstract")
    def from_abstract(request: AbstractRequest, _auth: str = Depends(authorize)):
        text = request.abstract.strip()
        if len(text) < 25:
            raise HTTPException(422, "Enter an abstract of at least 25 characters")
        if request.scope == "cross" and request.source_field not in known_fields:
            raise HTTPException(422, "Choose a source field for cross-field search")
        consume_quota(_auth)
        try:
            vector = encoder.encode(text)
        except QueryTooLong as exc:
            raise HTTPException(422, str(exc))
        except Exception as exc:
            print(f"Query encoder unavailable: {type(exc).__name__}", flush=True)
            raise HTTPException(503, "Query encoder unavailable; check local server logs")
        excluded = exact.get(text, [])
        found,provenance,details=results(vector,text,request.scope,request.source_field,excluded,
                                 request.hide_publisher_text,request.ranking,exclude_abstract=text if supabase_store is not None else None)
        return {"scope":request.scope,"excluded_exact":None if supabase_store is not None else len(excluded),
                "retrieval":retrieval_provenance()|details,"source_evidence":evidence_pass(text)["evidence"],"ranking":provenance,
                "results":found,"max_tokens":meta["max_seq_length"]}

    def query_text(request):
        problem=request.problem.strip()
        sections=[problem]
        if request.context and request.context.strip():sections.append("Context: "+request.context.strip())
        cleaned_constraints=[x.strip() for x in request.constraints if x.strip()]
        cleaned_failed=[x.strip() for x in request.failed_approaches if x.strip()]
        if cleaned_constraints:sections.append("Constraints: "+"; ".join(cleaned_constraints))
        if cleaned_failed:sections.append("Failed approaches: "+"; ".join(cleaned_failed))
        return problem,cleaned_constraints,cleaned_failed,"\n".join(sections)

    def execute_discovery(request: DiscoveryRequest):
        problem,cleaned_constraints,cleaned_failed,query=query_text(request)
        if request.scope == "cross" and request.source_field not in known_fields:
            raise HTTPException(422,"Choose a source field for cross-field discovery")
        try:
            vector=encoder.encode(RETRIEVAL_PREFIX + query)
        except QueryTooLong as exc:
            raise HTTPException(422,str(exc))
        except Exception as exc:
            print(f"Query encoder unavailable: {type(exc).__name__}",flush=True)
            raise HTTPException(503,"Query encoder unavailable; check server logs")
        found,provenance,details=results(vector,query,request.scope,request.source_field,(),
                                 request.hide_publisher_text,request.ranking,request.top_k)
        return {"schema_version":"2026-12-22","query":{"problem":problem,
                "constraints":cleaned_constraints,"failed_approaches":cleaned_failed,
                "scope":request.scope,"source_field":request.source_field},
                "retrieval":retrieval_provenance() | details | {"query_prefix":RETRIEVAL_PREFIX},"ranking":provenance,"results":found}

    app.state.execute_discovery=execute_discovery
    app.state.job_store=job_store

    @app.post("/v1/discover")
    def discover(request: DiscoveryRequest, _auth: str = Depends(authorize)):
        quota=consume_quota(_auth);response=execute_discovery(request)
        if quota is not None:response["quota"]=quota
        return response

    @app.post("/v1/discoveries",status_code=202)
    def create_discovery(request: DiscoveryRequest, _auth: str = Depends(authorize)):
        if job_store is None:raise HTTPException(503,"Durable discovery queue is not configured")
        quota=consume_quota(_auth);response=public_job(job_store.enqueue(request.model_dump(),owner_id=_auth))
        if quota is not None:response["quota"]=quota
        return response

    @app.get("/v1/discoveries/{job_id}")
    def get_discovery(job_id: str, _auth: str = Depends(authorize)):
        if job_store is None:raise HTTPException(503,"Durable discovery queue is not configured")
        job=job_store.get(job_id,owner_id=_auth)
        if not job:raise HTTPException(404,"Discovery job not found")
        return public_job(job)

    @app.get("/v1/models")
    def model_capabilities(_auth: str = Depends(authorize)):
        return {"schema_version":"2026-12-22","retrieval":{
                    "backend":"supabase_pgvector" if supabase_store is not None else ("external" if retrieval_backend is not None else "exact_numpy"),
                    "model":meta.get("model"),"revision":None if live_catalog is not None else meta.get("revision"),
                    "query_encoder_revision":meta.get("revision"),"papers":live_catalog["papers"] if live_catalog else len(ids),
                    "abstract_embeddings":live_catalog["abstract_embeddings"] if live_catalog else len(ids),
                    "dimension":meta.get("dimension"),"corpus_sha256":None if live_catalog is not None else meta.get("source_sha256"),
                    "vector_revision_verified":live_catalog is None},
                "reranking":{"configured":scientific_ranker is not None,
                    "model":getattr(scientific_ranker,"model",None),
                    "prompt_version":getattr(scientific_ranker,"prompt_version",None),
                    "candidate_depth":scientific_depth,
                    "strategy":"cascade10x4-v1" if scientific_depth>20 else "single_list"},
                "mathematics":{"configured":math_index is not None,
                    "passages":len(math_index.ids) if math_index is not None else 0,
                    "unit_schema":math_index.metadata.get("unit_schema") if math_index is not None else None,
                    "frontier_discovery":frontier_configured},
                "lean":{"configured":bool(lean_retrievers),
                    "declarations":len(lean_capability_source.ids) if lean_capability_source is not None else 0,
                    "method":lean_capability_source.metadata.get("method") if lean_capability_source is not None else None,
                    "retrieval_methods":list(lean_retrievers),
                    "reranking":{"configured":lean_ranker is not None,
                                 "model":getattr(lean_ranker,"model",None),
                                 "prompt_version":getattr(lean_ranker,"prompt_version",None),
                                 "candidate_depth":rerank_depth}},
                "explanation":{"configured":explainer is not None,
                    "model":getattr(explainer,"model",None),"prompt_version":getattr(explainer,"prompt_version",None)},
                "jobs":{"configured":job_store is not None},
                "quotas":{"configured":bool(daily_request_quota),"daily_requests":daily_request_quota or None}}

    @app.get("/v1/documents/{document_id:path}")
    def document_details(document_id: str, _auth: str = Depends(authorize)):
        if supabase_store is not None:
            try:record=supabase_store.paper(document_id)
            except Exception as exc:raise HTTPException(503,"Supabase paper lookup unavailable") from exc
            if record is not None:
                document=format_live_paper(record);add_live_passes([document])
                return {"kind":"abstract","document":document,"provenance":abstract_provenance(document_id,document["abstract"],record.get("source")),
                        "retrieval":retrieval_provenance()}
        elif document_id in ix:
            return {"kind":"abstract","document":paper(document_id),
                    "provenance":abstract_provenance(document_id),"retrieval":retrieval_provenance()}
        matches=[p for p in math_passages.values() if p["document_id"]==document_id]
        if not matches:raise HTTPException(404,"Document not found")
        versions={}
        for passage in matches:
            key=(passage["document_version"],passage["source_sha256"])
            if key not in versions:
                versions[key]={k:passage[k] for k in ("document_version","document_title","document_authors",
                    "source_url","license","source_sha256")}
                versions[key]["passage_ids"]=[]
            versions[key]["passage_ids"].append(passage["passage_id"])
        return {"kind":"mathematical_document","document_id":document_id,"versions":list(versions.values())}

    @app.get("/v1/passages/{passage_id}")
    def passage_details(passage_id: str, _auth: str = Depends(authorize)):
        if passage_id not in math_passages:raise HTTPException(404,"Passage not found")
        return math_passages[passage_id]

    @app.post("/v1/evidence/explain")
    def explain_connection(request: ExplanationRequest, _auth: str = Depends(authorize)):
        if explainer is None:raise HTTPException(503,"Evidence explanation provider is not configured")
        _,_,_,query=query_text(request)
        pid=request.source_id
        source_offset=0
        if request.source_kind=="paper" and supabase_store is not None:
            record=paper(pid)
            if not record["abstract"].strip():raise HTTPException(422,"Paper has no available abstract evidence")
            source={"id":pid,"title":record["title"],"text":record["abstract"]}
            extracted=record.get("structured_passes",{}).get("passes",{})
            allowed={"pass_1":("methods","results","limitations"),
                     "pass_2":("causal_summary","mechanism_types","constraints"),
                     "pass_3":("mechanism_family","structural_principle","system_dynamics")}
            source["derived_context"]={table:{name:str(entry["extraction"][name])[:400] for name in allowed[table]
                                      if entry["extraction"].get(name)} for table,entry in extracted.items() if table in allowed}
            source["derived_context"]={table:value for table,value in source["derived_context"].items() if value}
            provenance=abstract_provenance(pid,record["abstract"],record.get("bibliography",{}).get("source"))
        elif request.source_kind=="paper" and pid in ix:
            source={"id":pid,"title":corpus[pid].get("title"),"text":corpus[pid]["abstract"]}
            provenance=abstract_provenance(pid)
        elif request.source_kind=="passage" and pid in math_passages:
            passage=math_passages[pid]
            source={"id":pid,"title":passage["document_title"],"text":passage["text"]}
            provenance={key:passage[key] for key in ("document_id","document_version","document_authors",
                       "source_url","license","source_sha256","unit_id","source_char_start","source_char_end")}
            source_offset=passage["source_char_start"]
        elif request.source_kind=="lean" and pid in lean_records:
            source={"id":pid,"title":"Lean declaration","text":lean_records[pid]["text"]}
            provenance={key:lean_source.metadata[key] for key in ("source","license","corpus_sha256")}
        elif request.source_kind=="lean_statement" and pid in lean_statements:
            statement=lean_statements[pid]
            source={"id":pid,"title":"Lean declaration statement","text":statement["text"]}
            provenance={key:statement_source.metadata[key] for key in ("source","license","corpus_sha256")}
            provenance.update({key:statement.get(key) for key in ("original_text_sha256","original_char_end","transformation")})
        else:raise HTTPException(404,"Evidence source not found")
        quota=consume_quota(_auth)
        try:
            result=explainer.explain(query,source)
            # Validate at the service boundary as well as in provider adapters.
            from evidence_explanation import validate_evidence
            generation=result["generation"]
            if generation.get("derived_context_included") and supabase_store is not None and request.source_kind=="paper":
                provenance["derived_context"]={"scientific_status":"model_derived_unverified",
                    "record_hashes":{table:extracted[table]["record_sha256"] for table in source.get("derived_context",{})}}
            raw={k:v for k,v in result.items() if k not in ("generation","citations")}
            raw["quotes"]=[citation["quote"] for citation in result["citations"]]
            validated=validate_evidence(raw,source["text"])
            for citation in validated["citations"]:
                citation["source_char_start"]=source_offset+citation["char_start"]
                citation["source_char_end"]=source_offset+citation["char_end"]
        except Exception as exc:
            from deepseek_transport import DeepSeekRejected
            if isinstance(exc,DeepSeekRejected):
                print(f"Evidence explanation provider unavailable: HTTP {exc.status_code} ({exc.reason})",flush=True)
                raise HTTPException(503,detail={"error":"explanation_provider_unavailable","provider_status":exc.status_code,
                                                "provider_error":exc.reason,"retry_after_seconds":exc.retry_after}) from exc
            print(f"Evidence explanation unavailable: {type(exc).__name__}",flush=True)
            raise HTTPException(503,"Evidence explanation unavailable or citation validation failed")
        response={"schema_version":"2026-12-22","source_kind":request.source_kind,"source_id":pid,
                  "source_provenance":provenance,"hypothesis":validated,"generation":generation,
                  "quote_validation":"exact_source_substring","scientific_status":"unverified_hypothesis",
                  "offset_basis":"derived_statement" if request.source_kind=="lean_statement" else "stored_source"}
        if quota is not None:response["quota"]=quota
        return response

    @app.post("/v1/lean/discover")
    def discover_lean(request: LeanDiscoveryRequest, _auth: str = Depends(authorize)):
        index=lean_retrievers.get(request.retrieval_method)
        if index is None:raise HTTPException(503,"Requested Lean retrieval method is not configured")
        proof_state=request.proof_state.strip()
        if not proof_state:raise HTTPException(422,"Proof state is required")
        quota=consume_quota(_auth)
        limit=max(request.top_k,rerank_depth) if request.ranking=="llm" and lean_ranker is not None else request.top_k
        found=index.query(proof_state,limit=limit)
        metadata=index.metadata
        rows=[{"id":record["_id"],"source_kind":"lean_statement" if request.retrieval_method.startswith("statement_") else "lean",
               "declaration":record["text"],"retrieval_score":round(score,6),
               "retrieval_rank":i,"final_rank":i,"provenance":{"source":metadata["source"],
                "license":metadata["license"],"corpus_sha256":metadata["corpus_sha256"]}}
              for i,(record,score) in enumerate(found,1)]
        if request.retrieval_method.startswith("statement_"):
            for row,(record,_) in zip(rows,found):
                row["provenance"].update({key:record.get(key) for key in ("original_text_sha256","original_char_end","transformation")})
        provenance={"requested":request.ranking,"applied":"lexical","status":"not_requested",
                    "candidate_depth":0,"model":None,"prompt_version":None,"cache_hit":False}
        if request.ranking=="llm":
            depth=min(rerank_depth,len(rows));provenance.update(status="unavailable",candidate_depth=depth)
            if lean_ranker is not None and depth>=2:
                candidates=[{"id":row["id"],"title":"Lean declaration","abstract":row["declaration"]} for row in rows[:depth]]
                try:
                    decision=lean_ranker.rerank(proof_state,candidates);validate_decision(decision,candidates)
                    by_id={row["id"]:row for row in rows[:depth]}
                    rows=[by_id[pid] for pid in decision.ordered_ids]+rows[depth:]
                    for i,row in enumerate(rows,1):row["final_rank"]=i
                    provenance.update(applied="llm",status="ok",model=decision.model,
                        prompt_version=decision.prompt_version,cache_hit=decision.cache_hit,
                        request_id=decision.request_id,input_tokens=decision.input_tokens,output_tokens=decision.output_tokens)
                except Exception as exc:
                    provenance.update(status="fallback",error=type(exc).__name__)
                    from deepseek_transport import DeepSeekRejected
                    if isinstance(exc,DeepSeekRejected):
                        provenance.update(provider_status=exc.status_code,provider_error=exc.reason,retry_after_seconds=exc.retry_after)
        response={"schema_version":"2026-12-22","retrieval":{"backend":metadata["method"],
                  "source":metadata["source"],"corpus_sha256":metadata["corpus_sha256"],
                  "score_kind":{"char_tfidf":"tfidf_cosine_similarity","statement_char_tfidf":"tfidf_cosine_similarity",
                                 "bm25":"bm25","fusion":"reciprocal_rank_fusion",
                                 "statement_bm25":"bm25","statement_fusion":"reciprocal_rank_fusion"}[request.retrieval_method]},
                  "ranking":provenance,"results":rows[:request.top_k]}
        if quota is not None:response["quota"]=quota
        return response

    def math_results(request,vector,problem,cleaned_constraints,cleaned_failed,query,fields=()):
        candidate_limit = max(request.top_k, rerank_depth) if request.ranking == "llm" and reranker is not None else request.top_k
        if fields:
            found=math_index.query(vector,limit=candidate_limit,kinds=request.kinds,fields=fields)
        else:
            found=math_index.query(vector,limit=candidate_limit,kinds=request.kinds)
        rows=[]
        for i,(passage,score) in enumerate(found,1):
            row={**passage,"source_format":"abstract" if passage["document_id"].startswith("openalex:") else "full_text_passage","retrieval_score":round(score,4),"retrieval_rank":i,"final_rank":i}
            if token_counter is not None:row["actual_token_count"]=token_counter(passage["text"])
            rows.append(row)
        provenance={"requested":request.ranking,"applied":"embedding","status":"not_requested",
                    "candidate_depth":0,"model":None,"prompt_version":None,"cache_hit":False}
        if request.ranking=="llm":
            depth=min(rerank_depth,len(rows));provenance.update(status="unavailable",candidate_depth=depth)
            if reranker is not None and depth>=2:
                candidates=[{"id":row["passage_id"],
                    "title":f'{row["document_title"]} — {row["kind"]}'+(f': {row["heading"]}' if row.get("heading") else ""),
                    "abstract":row["text"]} for row in rows[:depth]]
                try:
                    decision=reranker.rerank(query,candidates);validate_decision(decision,candidates)
                    by_id={row["passage_id"]:row for row in rows[:depth]}
                    rows=[by_id[pid] for pid in decision.ordered_ids]+rows[depth:]
                    for i,row in enumerate(rows,1):row["final_rank"]=i
                    provenance.update(applied="llm",status="ok",model=decision.model,
                        prompt_version=decision.prompt_version,cache_hit=decision.cache_hit,
                        request_id=decision.request_id,input_tokens=decision.input_tokens,
                        output_tokens=decision.output_tokens)
                except Exception as exc:
                    provenance.update(status="fallback",error=type(exc).__name__)
                    from deepseek_transport import DeepSeekRejected
                    if isinstance(exc,DeepSeekRejected):
                        provenance.update(provider_status=exc.status_code,provider_error=exc.reason,retry_after_seconds=exc.retry_after)
        response={"schema_version":"2026-12-22","query":{"problem":problem,
                  "constraints":cleaned_constraints,"failed_approaches":cleaned_failed,
                  "kinds":request.kinds},"ranking":provenance,"results":rows[:request.top_k],
                  "retrieval":{"backend":"exact_numpy","model":math_index.metadata.get("model"),
                    "revision":math_index.metadata.get("revision"),"corpus_sha256":math_index.metadata.get("source_sha256"),
                    "passages_sha256":math_index.metadata.get("passages_sha256"),"score_kind":"cosine_similarity",
                    "query_prefix":RETRIEVAL_PREFIX}}
        return response

    @app.post("/v1/math/discover")
    def discover_math(request: MathDiscoveryRequest, _auth: str = Depends(authorize)):
        if math_index is None:raise HTTPException(503,"Mathematical passage index is not configured")
        quota=consume_quota(_auth)
        problem,cleaned_constraints,cleaned_failed,query=query_text(request)
        try:vector=encoder.encode(RETRIEVAL_PREFIX + query)
        except QueryTooLong as exc:raise HTTPException(422,str(exc))
        except Exception as exc:
            print(f"Query encoder unavailable: {type(exc).__name__}",flush=True)
            raise HTTPException(503,"Query encoder unavailable; check server logs")
        response=math_results(request,vector,problem,cleaned_constraints,cleaned_failed,query)
        if quota is not None:response["quota"]=quota
        return response

    @app.post("/v1/research/discover")
    def discover_frontier(request: FrontierDiscoveryRequest, _auth: str = Depends(authorize)):
        if not frontier_configured:raise HTTPException(503,"Field-attributed mathematics/CS passage index is not configured")
        quota=consume_quota(_auth)
        problem,constraints,failed,query=query_text(request)
        try:vector=encoder.encode(RETRIEVAL_PREFIX+query)
        except QueryTooLong as exc:raise HTTPException(422,str(exc))
        except Exception as exc:raise HTTPException(503,"Query encoder unavailable") from exc
        target_field=("ai_ml" if request.target_discipline=="computer_science" else "mathematics")
        source_field=target_field if target_field in known_fields else None
        scope="cross" if source_field else "all"
        donor_limit=20 if request.solver_context else request.donor_top_k
        donors,ranking,details=results(vector,query,scope,source_field,(),request.hide_publisher_text,request.ranking,donor_limit)
        # Both foundational mathematics and CS methods can inform either target.
        technical=math_results(request,vector,problem,constraints,failed,query,fields=("math.*","cs.*"))
        response={"schema_version":"2026-12-22","target_discipline":request.target_discipline,
                  "query":{"problem":problem,"constraints":constraints,"failed_approaches":failed},
                  "scientific_donors":{"scope":scope,"excluded_corpus_field":source_field,
                      "retrieval":retrieval_provenance()|details,"ranking":ranking,"results":donors[:request.donor_top_k]},
                  "technical_passages":technical,"technical_fields":["math.*","cs.*"]}
        if request.solver_context:
            from research_context import select_solver_context
            pool=math_index.solver_candidates(vector,query,kinds=request.kinds,fields=("math.*","cs.*")) if hasattr(math_index,"solver_candidates") else technical["results"]
            response["solver_context"]=select_solver_context(query,donors,pool)
        if quota is not None:response["quota"]=quota
        return response

    if local_solver is not None:
        from local_math_solver import LocalSolveRequest

        @app.get("/v1/research/solve/local/implementation/{family}")
        def solver_implementation(family: Literal["minimum_assignment","maximum_flow"], interface: Literal["library","stdio"]="library", _auth: str = Depends(authorize)):
            from fastapi.responses import PlainTextResponse
            from verified_combinatorial import python_implementation
            return PlainTextResponse(python_implementation(family,interface),headers={
                "Content-Disposition":f'attachment; filename="{family}.py"'})

        @app.post("/v1/research/solve/local")
        def solve_local(request: LocalSolveRequest, lean: bool = False, _auth: str = Depends(authorize)):
            quota=consume_quota(_auth)
            response=local_solver(request)
            if lean and response["status"]=="infeasible":
                from proofs.obstruction import prove
                from subprocess import TimeoutExpired
                try:
                    response["lean_proof"]=prove(request,response["certificate"])
                except (OSError,ValueError,TimeoutExpired) as exc:
                    raise HTTPException(503,"Lean proof verification unavailable") from exc
            if quota is not None:response["quota"]=quota
            return response

    if problem_router is not None:
        from problem_router import ProblemRequest

        @app.post("/v1/research/solve/problem")
        def solve_problem(request: ProblemRequest, _auth: str = Depends(authorize)):
            quota=consume_quota(_auth)
            result=problem_router(request.problem)
            if quota is not None:result["quota"]=quota
            return result

    @app.post("/api/feedback")
    def feedback(item: Feedback, _auth: str = Depends(authorize)):
        if item.source==item.target:raise HTTPException(400,"Invalid pair")
        if supabase_store is not None:
            try:valid=supabase_store.papers([item.source,item.target])
            except ValueError as exc:raise HTTPException(400,"Invalid pair") from exc
            except Exception as exc:raise HTTPException(503,"Supabase paper lookup unavailable") from exc
            if len(valid)!=2:raise HTTPException(400,"Invalid pair")
        elif item.source not in ix or item.target not in ix:raise HTTPException(400,"Invalid pair")
        with Path(feedback_path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(item.model_dump() | {"time": int(time.time())}) + "\n")
        return {"saved": True}

    return app

def load_app():
    supabase_store=None
    if supabase_url:=os.environ.get("RESEARCHLINKS_SUPABASE_URL"):
        from supabase_humboldt import SupabaseHumboldt
        if os.environ.get("RESEARCHLINKS_QDRANT_URL"):raise ValueError("Choose Supabase or Qdrant")
        supabase_store=SupabaseHumboldt(supabase_url,os.environ.get("RESEARCHLINKS_SUPABASE_KEY",""),
                                         filtered_rpc=os.environ.get("RESEARCHLINKS_SUPABASE_FILTERED_RPC","")=="1")
        manifest=Path(os.environ.get("RESEARCHLINKS_ENCODER_MANIFEST",str(ROOT/"data/bge_encoder_manifest.json")))
        meta=json.loads(manifest.read_text(encoding="utf-8"))
        ids=[];vectors=None;corpus={};fields={}
    else:
        ids, vectors, meta = load_index(INDEX_PATH, CORPUS_PATH)
        corpus = {r["id"]: r for r in (json.loads(line) for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines())}
        fields = json.loads((RAW / "humboldt_crossfield_labels.json").read_text(encoding="utf-8"))["fields"]
    reranker=None
    model=os.environ.get("RESEARCHLINKS_OPENAI_MODEL")
    deepseek_model=os.environ.get("RESEARCHLINKS_DEEPSEEK_MODEL")
    if model and deepseek_model:
        raise ValueError("Configure only one scientific reranking provider")
    if deepseek_model:
        from reranking import CachedReranker, DeepSeekReranker
        effort=os.environ.get("RESEARCHLINKS_DEEPSEEK_REASONING_EFFORT","none")
        output_limit=512 if effort=="none" else 2048
        reranker=CachedReranker(DeepSeekReranker(deepseek_model,reasoning_effort=effort,max_output_tokens=output_limit),
                                ROOT/"data/rerank_cache/deepseek")
    if model:
        from reranking import CachedReranker, OpenAIReranker
        reranker=CachedReranker(OpenAIReranker(model),ROOT/"data/rerank_cache/openai")
    lean_reranker=None
    if lean_model:=os.environ.get("RESEARCHLINKS_LEAN_RERANK_MODEL"):
        from reranking import CachedReranker, OpenAILeanReranker
        lean_reranker=CachedReranker(OpenAILeanReranker(lean_model),ROOT/"data/rerank_cache/lean")
    raw_hashes=os.environ.get("RESEARCHLINKS_API_KEY_SHA256","")
    api_key_hashes=tuple(value.strip() for value in raw_hashes.split(",") if value.strip())
    if supabase_store is not None and not api_key_hashes:
        raise ValueError("Live Supabase serving requires a configured ResearchLinks API key")
    job_store=None
    if job_path:=os.environ.get("RESEARCHLINKS_JOB_DB"):
        from discovery_jobs import JobStore
        job_store=JobStore(Path(job_path))
    daily_quota=int(os.environ.get("RESEARCHLINKS_DAILY_REQUEST_QUOTA","0"))
    quota_store=None
    if quota_path:=os.environ.get("RESEARCHLINKS_QUOTA_DB"):
        from operations import QuotaStore
        quota_store=QuotaStore(Path(quota_path))
    retrieval_backend=None
    if qdrant_url:=os.environ.get("RESEARCHLINKS_QDRANT_URL"):
        from retrieval import QdrantBackend
        collection=os.environ.get("RESEARCHLINKS_QDRANT_COLLECTION")
        if not collection:raise ValueError("RESEARCHLINKS_QDRANT_COLLECTION is required")
        retrieval_backend=QdrantBackend(qdrant_url,collection,meta["revision"],ids,
                                         source_sha256=meta["source_sha256"],
                                         api_key=os.environ.get("QDRANT_API_KEY"))
    math_index=None
    math_index_path=os.environ.get("RESEARCHLINKS_MATH_INDEX")
    math_passages_path=os.environ.get("RESEARCHLINKS_MATH_PASSAGES")
    if bool(math_index_path)!=bool(math_passages_path):raise ValueError("Both mathematical index paths are required")
    if math_index_path:
        from math_search import MathIndex
        math_index=MathIndex(Path(math_index_path),Path(math_passages_path))
        if any(math_index.metadata.get(key)!=meta.get(key) for key in ("model","revision","model_files_sha256")):
            raise ValueError("Mathematical index and query encoder are incompatible")
    lean_index=None
    lean_corpus_path=os.environ.get("RESEARCHLINKS_LEAN_CORPUS")
    lean_index_path=os.environ.get("RESEARCHLINKS_LEAN_INDEX")
    lean_bm25_path=os.environ.get("RESEARCHLINKS_LEAN_BM25_INDEX")
    if bool(lean_corpus_path)!=bool(lean_index_path or lean_bm25_path):raise ValueError("Lean corpus and at least one index path are required")
    if lean_index_path:
        from lean_search import LeanLexicalIndex
        lean_index=LeanLexicalIndex(Path(lean_corpus_path),Path(lean_index_path),matrix_layout="csc")
    lean_bm25_index=None
    if lean_bm25_path:
        from lean_bm25 import LeanBM25Index
        lean_bm25_index=LeanBM25Index(Path(lean_corpus_path),Path(lean_bm25_path),shared_corpus=lean_index)
    lean_statement_index=None
    statement_path=os.environ.get("RESEARCHLINKS_LEAN_STATEMENT_CORPUS")
    statement_index_path=os.environ.get("RESEARCHLINKS_LEAN_STATEMENT_INDEX")
    statement_bm25_path=os.environ.get("RESEARCHLINKS_LEAN_STATEMENT_BM25_INDEX")
    if bool(statement_path)!=bool(statement_index_path or statement_bm25_path):
        raise ValueError("Statement corpus and one or more index paths are required")
    if statement_index_path:
        from lean_search import LeanLexicalIndex
        lean_statement_index=LeanLexicalIndex(Path(statement_path),Path(statement_index_path),matrix_layout="csc")
    lean_statement_bm25_index=None
    if statement_bm25_path:
        from lean_bm25 import LeanBM25Index
        lean_statement_bm25_index=LeanBM25Index(Path(statement_path),Path(statement_bm25_path),shared_corpus=lean_statement_index)
    explainer=None
    explanation_model=os.environ.get("RESEARCHLINKS_EXPLANATION_MODEL")
    deepseek_explanation=os.environ.get("RESEARCHLINKS_DEEPSEEK_EXPLANATION_MODEL")
    if explanation_model and deepseek_explanation:raise ValueError("Configure one explanation provider")
    cache=os.environ.get("RESEARCHLINKS_EXPLANATION_CACHE")
    if explanation_model:
        from evidence_explanation import OpenAIExplainer
        explainer=OpenAIExplainer(explanation_model,cache_dir=Path(cache) if cache else None)
    if deepseek_explanation:
        from evidence_explanation import DeepSeekExplainer
        explainer=DeepSeekExplainer(deepseek_explanation,cache_dir=Path(cache) if cache else None)
    encoder_device=os.environ.get("RESEARCHLINKS_ENCODER_DEVICE","mps" if sys.platform=="darwin" else "cpu")
    local_solver=None
    if os.environ.get("RESEARCHLINKS_LOCAL_SOLVER")=="1":
        if not api_key_hashes:raise ValueError("Local solving requires a configured ResearchLinks API key")
        from local_math_solver import create_local_solver
        local_solver=create_local_solver()
    problem_router=None
    if os.environ.get("RESEARCHLINKS_PROBLEM_ROUTER")=="1":
        if local_solver is None:raise ValueError("Problem translation requires the authenticated local solver")
        from problem_router import configured_router
        problem_router=configured_router(local_solver)
    return create_app(ids, vectors, meta, corpus, fields, QueryEncoder(meta,device=encoder_device),
                      token_counter=TokenCounter(MODEL, meta),reranker=reranker,
                      api_key_hashes=api_key_hashes,job_store=job_store,quota_store=quota_store,
                      daily_request_quota=daily_quota,
                      request_log=os.environ.get("RESEARCHLINKS_REQUEST_LOG")=="1",
                      retrieval_backend=retrieval_backend,math_index=math_index,lean_index=lean_index,
                      explainer=explainer,lean_bm25_index=lean_bm25_index,lean_statement_index=lean_statement_index,
                      lean_reranker=lean_reranker,lean_statement_bm25_index=lean_statement_bm25_index,
                      scientific_rerank_depth=int(os.environ.get("RESEARCHLINKS_SCIENTIFIC_RERANK_DEPTH","10")),
                      supabase_store=supabase_store,local_solver=local_solver,problem_router=problem_router)
