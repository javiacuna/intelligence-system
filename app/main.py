"""Intelligence System API: async endpoints, Redis, conversations, RAG, HITL and Phoenix traces.

    POST /tasks                 enqueue a question → 202 + job_id + conversation_id, in milliseconds
                                (send conversation_id to ask a follow-up in the same conversation)
    GET  /tasks/{job_id}        status and result (polling)
    GET  /tasks                 latest jobs
    POST /tasks/{job_id}/approve   human decision for a job in WAITING_APPROVAL (hitl.py)
    GET  /conversations/{id}    turns of a conversation, read from the LangGraph checkpoint
    GET  /knowledge/search      hybrid search over the documentation (the same the knowledge agent uses)
    GET  /knowledge/status      vector store, collection, chunks and vectors
    POST /knowledge/ingest      incremental ingestion of knowledge/ (only new or changed chunks)
    GET  /outbox                reports "sent by email" (the simulated side effect)
    GET  /health                Redis, knowledge base, workers and queue

No endpoint runs the agents: they only read/write Redis with the async client, so the event loop is never
blocked and the API answers while the workers are busy.

Run:  uvicorn app.main:app --reload       (Redis on REDIS_URL, Phoenix on PHOENIX_COLLECTOR_ENDPOINT)
"""

import inspect
import json
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, status
from redis import asyncio as aioredis
from redis.exceptions import RedisError

from app.checkpointer import open_checkpointer
from app.config import load_settings
from app.graph import OUTBOX_KEY, build_task_graph
from app.hitl import router as hitl_router
from app.jobs import ConversationBusy, JobStore
from app.observability import setup_tracing, shutdown_tracing
from app.orchestrator.agents.llm import model_names
from app.rag.ingest import ingest
from app.rag.models import DocType, IngestReport, KnowledgeQuery, KnowledgeResult
from app.rag.service import open_knowledge_base
from app.schemas import ConversationView, JobView, TaskCreated, TaskRequest
from app.worker import Worker

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: tracing → Redis → checkpointer → knowledge base → graph → workers. Shutdown in reverse order."""
    settings = load_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one line per HTTP call to Chroma/Phoenix is noise
    setup_tracing(settings)   # before building the graph, so every component is traced
    async with AsyncExitStack() as stack:
        redis = aioredis.from_url(settings.redis_url, decode_responses=True)
        stack.push_async_callback(redis.aclose)
        checkpointer = await open_checkpointer(settings.checkpointer, settings.redis_url, redis, stack,
                                               settings.checkpoint_ttl_seconds)
        knowledge_base = await open_knowledge_base(settings, redis, stack)
        graph = build_task_graph(checkpointer, redis, settings, knowledge_base=knowledge_base)
        app.state.settings, app.state.redis, app.state.graph = settings, redis, graph
        app.state.knowledge = knowledge_base
        app.state.jobs = JobStore(redis, settings.job_ttl_seconds)
        app.state.worker = None
        if settings.run_worker_in_api:
            app.state.worker = Worker(app.state.jobs, graph, settings)
            app.state.worker.start()
        logger.info("API ready (worker in process: %s)", settings.run_worker_in_api)
        try:
            yield
        finally:
            if app.state.worker:
                await app.state.worker.stop()
    shutdown_tracing()


# FastAPI ≥ 0.16x traces every HTTP request by itself when there is a global OpenTelemetry provider. Those spans
# (one per poll of GET /tasks/{id}) would be separate ~5 ms traces in Phoenix and drag down the p50/p95 of the
# project, which should measure agent EXECUTIONS. They are turned off; the API latency is measured by the load test.
_options = {"telemetry": {"tracing": False}} if "telemetry" in inspect.signature(FastAPI.__init__).parameters else {}
app = FastAPI(title="Intelligence System API", version="2.0.0", lifespan=lifespan,
              description=("Asistente de compra de auriculares y parlantes: supervisor multi-agente (mercado + RAG), "
                           "conversaciones persistentes en Redis, aprobación humana y trazas en Phoenix."),
              **_options)
app.include_router(hitl_router)


def redis_unavailable(error: RedisError) -> HTTPException:
    logger.error("Redis error: %s", error)
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                         detail="Redis no está disponible. Intentá de nuevo en unos segundos.")


@app.post("/tasks", response_model=TaskCreated, status_code=status.HTTP_202_ACCEPTED, tags=["tasks"],
          responses={409: {"description": "The conversation already has a job running or waiting for approval"}})
async def create_task(body: TaskRequest, request: Request) -> TaskCreated:
    """Registers the job (PENDING) and enqueues it. Answers at once: the work happens in a worker."""
    try:
        job = await request.app.state.jobs.create(body.task, body.deliver_to, body.conversation_id)
    except ConversationBusy as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except RedisError as e:
        raise redis_unavailable(e)
    return TaskCreated(job_id=job.job_id, conversation_id=job.conversation_id, status=job.status,
                       status_url=f"/tasks/{job.job_id}")


@app.get("/tasks/{job_id}", response_model=JobView, tags=["tasks"],
         responses={404: {"description": "The job does not exist (or expired)"}})
async def get_task(job_id: str, request: Request) -> JobView:
    try:
        job = await request.app.state.jobs.get(job_id)
    except RedisError as e:
        raise redis_unavailable(e)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No existe el job {job_id}")
    return job


@app.get("/tasks", response_model=list[JobView], tags=["tasks"])
async def list_tasks(request: Request, limit: int = Query(20, ge=1, le=200)) -> list[JobView]:
    try:
        return await request.app.state.jobs.list(limit)
    except RedisError as e:
        raise redis_unavailable(e)


@app.get("/conversations/{conversation_id}", response_model=ConversationView, tags=["conversations"],
         responses={404: {"description": "The conversation does not exist (or its checkpoints expired)"}})
async def get_conversation(conversation_id: str, request: Request) -> ConversationView:
    """The history comes from the checkpointer, not from the job records: it is the state the agents see."""
    try:
        snapshot = await request.app.state.graph.aget_state({"configurable": {"thread_id": conversation_id}})
        active = await request.app.state.jobs.active_job(conversation_id)
    except RedisError as e:
        raise redis_unavailable(e)
    values = snapshot.values or {}
    if not values:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No existe la conversación {conversation_id}")
    return ConversationView(conversation_id=conversation_id, turns=values.get("turns", []),
                            approvals=values.get("approvals", []), active_job_id=active, next=list(snapshot.next))


def knowledge_or_503(request: Request):
    if request.app.state.knowledge is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="La base de conocimiento no está disponible (revisá VECTOR_STORE y el servicio).")
    return request.app.state.knowledge


@app.get("/knowledge/search", response_model=KnowledgeResult, tags=["knowledge"])
async def knowledge_search(request: Request, q: str = Query(min_length=3, max_length=500),
                           product: str | None = None, doc_type: DocType | None = None,
                           top_k: int = Query(4, ge=1, le=8)) -> KnowledgeResult:
    """Hybrid search (vectors + BM25 + RRF) with optional filters, without going through the agents."""
    return await knowledge_or_503(request).search(KnowledgeQuery(query=q, product=product, doc_type=doc_type, top_k=top_k))


@app.get("/knowledge/status", tags=["knowledge"])
async def knowledge_status(request: Request) -> dict:
    return await knowledge_or_503(request).status()


@app.post("/knowledge/ingest", response_model=IngestReport, tags=["knowledge"])
async def knowledge_ingest(request: Request, rebuild: bool = False) -> IngestReport:
    """Incremental: only new or changed chunks are embedded (rebuild=true re-indexes everything)."""
    kb, settings = knowledge_or_503(request), request.app.state.settings
    try:
        return await ingest(kb.store, kb.embeddings, request.app.state.redis, Path(settings.knowledge_dir),
                            settings.embedding_model, rebuild=rebuild)
    except RedisError as e:
        raise redis_unavailable(e)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"La ingesta falló: {type(e).__name__}: {e}")


@app.get("/outbox", tags=["human-in-the-loop"])
async def outbox(request: Request, limit: int = Query(20, ge=1, le=200)) -> list[dict]:
    """Reports sent by email (simulated). They only show up after a human approved the delivery."""
    try:
        return [json.loads(m) for m in await request.app.state.redis.lrange(OUTBOX_KEY, -limit, -1)]
    except RedisError as e:
        raise redis_unavailable(e)


@app.get("/health", tags=["ops"])
async def health(request: Request) -> dict:
    """ok: everything works. degraded: Redis works but the documentation is not available or not indexed."""
    state = request.app.state
    try:
        await state.redis.ping()
        queued = await state.jobs.queue_length()
    except RedisError as e:
        raise redis_unavailable(e)
    knowledge: dict = {"ready": False, "error": "no disponible"}
    if state.knowledge is not None:
        try:
            knowledge = await state.knowledge.status()
        except Exception as e:
            knowledge = {"ready": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}
    return {"status": "ok" if knowledge.get("ready") else "degraded", "redis": "ok",
            "checkpointer": state.settings.checkpointer, "knowledge": knowledge, "queued_jobs": queued,
            "worker_loops": state.worker.size if state.worker else 0,
            "models": {"provider": os.getenv("LLM_PROVIDER", "gemini"), "supervisor": model_names("supervisor"),
                       "workers": model_names("worker"), "embeddings": state.settings.embedding_model},
            "tracing": state.settings.phoenix_project if state.settings.phoenix_enabled else "disabled"}
