"""Opening the knowledge base at startup (API and worker), with the ingestion when it is needed.

- RAG_AUTO_INGEST=true (default): if the store has fewer vectors than chunks (first start, documents changed
  or the volume was deleted), the incremental ingestion runs before taking jobs. With Docker Compose the
  `ingest` service already did it, so here it is a no-op that costs one count().
- If the vector store cannot be reached, the system still starts: the knowledge agent answers that the
  documentation is not available and /health shows it (degraded, not down).
"""

import logging
from contextlib import AsyncExitStack
from pathlib import Path

from redis import asyncio as aioredis

from app.rag.ingest import ingest
from app.rag.retriever import KnowledgeBase

logger = logging.getLogger("app.rag")


async def open_knowledge_base(settings, redis: aioredis.Redis, stack: AsyncExitStack) -> KnowledgeBase | None:
    try:
        kb = await KnowledgeBase.open(settings, stack)
    except Exception as e:
        logger.error("knowledge base unavailable (%s: %s): the agents will run without documentation",
                     type(e).__name__, e)
        return None
    status = await kb.status()
    if not status["ready"] and settings.rag_auto_ingest:
        logger.info("knowledge base not ready (%d/%d vectors): running the ingestion", status["vectors"], status["chunks"])
        try:
            report = await ingest(kb.store, kb.embeddings, redis, Path(settings.knowledge_dir), settings.embedding_model)
            logger.info("ingestion: %s", report.model_dump())
        except Exception as e:   # e.g. no quota for embeddings: BM25 still works
            logger.error("ingestion failed (%s: %s): lexical search only until it runs", type(e).__name__, e)
    logger.info("knowledge base: %s", await kb.status())
    return kb
