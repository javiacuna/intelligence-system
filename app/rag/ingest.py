"""Incremental ingestion: embeds and indexes only the chunks that are new or changed.

The manifest (chunk_id → content_hash) lives in Redis, next to the rest of the system's state:
    rag:manifest:<store>:<collection>   HASH

- New chunk → embed + upsert.  Changed text or embedding model (different hash) → re-embed + upsert.
- Chunk no longer in the documents → deleted from the store.  Same hash → nothing (no API calls, no cost).
- If the store is empty but the manifest is not (the volume was deleted), everything is re-indexed.

Embeddings are requested in batches with retries on 429 (free tier rate limits).
"""

import asyncio
import logging
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings
from redis import asyncio as aioredis

from app.rag.documents import load_chunks
from app.rag.models import Chunk, IngestReport
from app.rag.stores import VectorStore

logger = logging.getLogger("app.rag.ingest")

BATCH_SIZE = 32
RETRY_WAITS = (15, 30, 60)   # seconds between attempts when the embeddings API answers 429 / 503


def manifest_key(store: VectorStore) -> str:
    return f"rag:manifest:{store.name}:{store.collection}"


async def embed_batch(embeddings: Embeddings, texts: list[str]) -> list[list[float]]:
    for attempt, wait in enumerate((*RETRY_WAITS, None), start=1):
        try:
            return await embeddings.aembed_documents(texts)
        except Exception as e:
            transient = any(code in str(e) for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
            if not transient or wait is None:
                raise
            logger.warning("embeddings: %s; retry %d in %d s", str(e).splitlines()[0][:100], attempt, wait)
            await asyncio.sleep(wait)
    raise RuntimeError("unreachable")


async def ingest(store: VectorStore, embeddings: Embeddings, redis: aioredis.Redis, knowledge_dir: Path,
                 embedding_model: str, rebuild: bool = False) -> IngestReport:
    started = time.perf_counter()
    chunks = await asyncio.to_thread(load_chunks, knowledge_dir, embedding_model)   # disk I/O off the event loop
    key = manifest_key(store)
    manifest = {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
                for k, v in (await redis.hgetall(key)).items()}
    if rebuild or await store.count() == 0:
        if manifest:
            logger.info("the store is empty or a rebuild was requested: re-indexing everything")
        manifest = {}

    current = {c.chunk_id: c for c in chunks}
    to_embed: list[Chunk] = [c for c in chunks if manifest.get(c.chunk_id) != c.content_hash]
    added = sum(c.chunk_id not in manifest for c in to_embed)
    stale = [cid for cid in manifest if cid not in current]

    for start in range(0, len(to_embed), BATCH_SIZE):
        batch = to_embed[start:start + BATCH_SIZE]
        vectors = await embed_batch(embeddings, [c.text for c in batch])
        await store.upsert(batch, vectors)
        await redis.hset(key, mapping={c.chunk_id: c.content_hash for c in batch})   # progress survives a crash
        logger.info("indexed %d/%d chunks", min(start + BATCH_SIZE, len(to_embed)), len(to_embed))
    if stale:
        await store.delete(stale)
        await redis.hdel(key, *stale)
    if rebuild or not manifest:   # drop manifest entries of a previous, different corpus
        extra = [cid for cid in (await redis.hkeys(key)) if (cid.decode() if isinstance(cid, bytes) else cid) not in current]
        if extra:
            await redis.hdel(key, *extra)

    return IngestReport(store=store.name, collection=store.collection, embedding_model=embedding_model,
                        documents=len({c.doc_id for c in chunks}), chunks=len(chunks), added=added,
                        updated=len(to_embed) - added, unchanged=len(chunks) - len(to_embed), deleted=len(stale),
                        seconds=round(time.perf_counter() - started, 2))
