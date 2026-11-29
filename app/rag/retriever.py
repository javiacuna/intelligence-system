"""Hybrid retrieval (semantic + lexical, fused with RRF) and the KnowledgeBase facade the agents use.

    query ─┬─► embed (Gemini, async) ─► vector store (top N, metadata filter) ─┐
           │                                                                   ├─► RRF ─► top k
           └─► BM25 over the chunks (top N, same filter) ──────────────────────┘

- Why hybrid: embeddings catch paraphrases ("cuánto aguanta la batería" ≈ "autonomía"), BM25 catches exact
  terms the embeddings blur ("IPX4", "LDAC", "PartyLink", "firmware 2.1.4"). The module 4 evaluation showed
  the fusion beats both alone.
- Reciprocal Rank Fusion: score = Σ weight / (60 + rank). It uses positions, not raw scores, so a cosine
  similarity and a BM25 score (different scales) can be combined without normalizing them.
- The BM25 corpus and the text of the results come from the documents on disk (the same chunking as the
  ingestion); the vector store only has to answer "which IDs are closest".
- Each search is a RETRIEVER span in Phoenix (query, filter, documents with scores), with the query
  embedding as a child EMBEDDING span.
"""

import asyncio
import json
import logging
import time
from contextlib import AsyncExitStack
from pathlib import Path

from langchain_core.embeddings import Embeddings
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from rank_bm25 import BM25Okapi

from app.rag.documents import load_chunks
from app.rag.embeddings import build_embeddings
from app.rag.models import Chunk, KnowledgeQuery, KnowledgeResult, RetrievedChunk
from app.rag.stores import ChromaStore, MemoryStore, PineconeStore, VectorStore, matches
from app.rag.text import tokenize

logger = logging.getLogger("app.rag")

RRF_K = 60   # the constant of the original RRF paper: damps the weight of the very first positions


class KnowledgeBaseNotReady(RuntimeError):
    """The vector store is empty or out of date: run the ingestion."""


def _span_parent():
    """Hang the RAG spans from the tool that called them (LangChain spans are not 'current' in OTel)."""
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor, get_current_span

        if not LangChainInstrumentor().is_instrumented_by_opentelemetry:   # tracing off (tests): no parent
            return None
        parent = get_current_span()
        return trace.set_span_in_context(parent) if parent is not None else None
    except Exception:
        return None


class KnowledgeBase:
    def __init__(self, store: VectorStore, embeddings: Embeddings, chunks: list[Chunk], embedding_model: str,
                 candidates: int = 10, vector_weight: float = 0.5):
        self.store = store
        self.embeddings = embeddings
        self.embedding_model = embedding_model
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.candidates = candidates
        self.vector_weight = vector_weight
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self._tracer = trace.get_tracer("app.rag")

    # ------------------------------------------------------------------ construction
    @classmethod
    async def open(cls, settings, stack: AsyncExitStack) -> "KnowledgeBase":
        """Connects to the configured store; the stack closes it when the app or worker stops."""
        embeddings = build_embeddings(settings.embedding_provider, settings.embedding_model, settings.embedding_dimension)
        # Reading and chunking the files is blocking disk I/O: in a thread, the event loop stays free
        chunks = await asyncio.to_thread(load_chunks, Path(settings.knowledge_dir), settings.embedding_model)
        store = await open_store(settings)
        stack.push_async_callback(store.close)
        return cls(store, embeddings, chunks, settings.embedding_model, settings.rag_candidates, settings.rag_vector_weight)

    async def status(self) -> dict:
        vectors = await self.store.count()
        return {"store": self.store.name, "collection": self.store.collection, "chunks": len(self.chunks),
                "vectors": vectors, "ready": vectors >= len(self.chunks), "embedding_model": self.embedding_model}

    # ------------------------------------------------------------------ search
    def _bm25_ranking(self, query: str, where: dict | None, k: int) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(((c.chunk_id, float(s)) for c, s in zip(self.chunks, scores)
                         if s > 0 and matches(c.metadata(), where)), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    async def _vector_ranking(self, query: str, where: dict | None, k: int) -> list[tuple[str, float]]:
        with self._tracer.start_as_current_span("rag.embed_query") as span:
            span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.EMBEDDING.value)
            span.set_attribute(SpanAttributes.EMBEDDING_MODEL_NAME, self.embedding_model)
            span.set_attribute("embedding.embeddings.0.embedding.text", query)
            vector = await self.embeddings.aembed_query(query)
        hits = await self.store.query(vector, k, where)
        return [(cid, score) for cid, score in hits if cid in self.by_id]   # ignore stale IDs

    async def search(self, request: KnowledgeQuery) -> KnowledgeResult:
        where = {k: v for k, v in (("product", request.product), ("doc_type", request.doc_type)) if v}
        with self._tracer.start_as_current_span("rag.hybrid_search", context=_span_parent()) as span:
            span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
            span.set_attribute(SpanAttributes.INPUT_VALUE, request.query)
            span.set_attribute("metadata", json.dumps({"filter": where, "store": self.store.name}, ensure_ascii=False))
            started = time.perf_counter()
            try:
                vector = await self._vector_ranking(request.query, where or None, self.candidates)
            except Exception as e:   # the store or the embeddings failed: keep going with BM25, and say so
                logger.warning("vector search failed (%s): lexical results only", e)
                span.record_exception(e)
                vector = []
            lexical = self._bm25_ranking(request.query, where or None, self.candidates)

            fused: dict[str, float] = {}
            for weight, ranking in ((self.vector_weight, vector), (1 - self.vector_weight, lexical)):
                for rank, (cid, _) in enumerate(ranking, start=1):
                    fused[cid] = fused.get(cid, 0.0) + weight / (RRF_K + rank)
            vector_rank = {cid: n for n, (cid, _) in enumerate(vector, start=1)}
            bm25_rank = {cid: n for n, (cid, _) in enumerate(lexical, start=1)}
            best = sorted(fused.items(), key=lambda x: x[1], reverse=True)[: request.top_k]

            results = []
            for i, (cid, score) in enumerate(best):
                chunk = self.by_id[cid]
                results.append(RetrievedChunk(ref=f"{chunk.title} › {chunk.section}", chunk_id=cid, doc_id=chunk.doc_id,
                                              title=chunk.title, product=chunk.product, doc_type=chunk.doc_type,
                                              section=chunk.section, text=chunk.text, score=round(score, 5),
                                              vector_rank=vector_rank.get(cid), bm25_rank=bm25_rank.get(cid)))
                prefix = f"retrieval.documents.{i}.document"
                span.set_attribute(f"{prefix}.id", cid)
                span.set_attribute(f"{prefix}.content", chunk.text)
                span.set_attribute(f"{prefix}.score", round(score, 5))
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, f"{len(results)} fragmentos en {time.perf_counter() - started:.2f} s")
            span.set_status(Status(StatusCode.OK))
        return KnowledgeResult(query=request.query, product=request.product, doc_type=request.doc_type,
                               found=bool(results), chunks=results,
                               error=None if results else "No hay fragmentos relevantes en la documentación.")


async def open_store(settings) -> VectorStore:
    kind = settings.vector_store
    if kind == "memory":
        return MemoryStore(settings.rag_collection)
    if kind == "chroma":
        return await ChromaStore.connect(settings.chroma_url, settings.rag_collection)
    if kind == "pinecone":
        if not settings.pinecone_api_key:
            raise ValueError("VECTOR_STORE=pinecone needs PINECONE_API_KEY")
        return await PineconeStore.connect(settings.pinecone_api_key, settings.pinecone_index, settings.rag_collection,
                                           settings.embedding_dimension, settings.pinecone_cloud, settings.pinecone_region)
    raise ValueError(f"VECTOR_STORE must be chroma, pinecone or memory, not {kind!r}")
