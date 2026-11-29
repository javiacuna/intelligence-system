"""Indexes the documents of knowledge/ in the configured vector store (incremental).

    python scripts/ingest.py              only new or changed chunks (the second run costs nothing)
    python scripts/ingest.py --rebuild    re-embeds everything (e.g. after changing EMBEDDING_MODEL)
    python scripts/ingest.py --search "garantía de las bisagras" --product "AudioZen X"

With Docker Compose it runs as the one-shot `ingest` service before the API and the worker start.
It waits for the vector store (Chroma may take a few seconds to accept connections).
"""

import argparse
import asyncio
import json
import logging
import sys
from contextlib import AsyncExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from redis import asyncio as aioredis  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.rag.ingest import ingest  # noqa: E402
from app.rag.models import KnowledgeQuery  # noqa: E402
from app.rag.retriever import KnowledgeBase  # noqa: E402

logger = logging.getLogger("ingest")


async def open_with_retries(settings, stack: AsyncExitStack, attempts: int = 20) -> KnowledgeBase:
    for attempt in range(1, attempts + 1):
        try:
            return await KnowledgeBase.open(settings, stack)
        except Exception as e:
            if attempt == attempts:
                raise
            logger.info("vector store not ready (%s); retry %d/%d in 2 s", type(e).__name__, attempt, attempts)
            await asyncio.sleep(2)
    raise RuntimeError("unreachable")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="re-embed and re-index every chunk")
    parser.add_argument("--search", help="after indexing, run a test query")
    parser.add_argument("--product")
    parser.add_argument("--doc-type")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one line per HTTP call to Chroma/Phoenix is noise
    settings = load_settings()
    async with AsyncExitStack() as stack:
        redis = aioredis.from_url(settings.redis_url, decode_responses=True)
        stack.push_async_callback(redis.aclose)
        kb = await open_with_retries(settings, stack)
        report = await ingest(kb.store, kb.embeddings, redis, Path(settings.knowledge_dir),
                              settings.embedding_model, rebuild=args.rebuild)
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
        print(json.dumps(await kb.status(), indent=2, ensure_ascii=False))
        if args.search:
            result = await kb.search(KnowledgeQuery(query=args.search, product=args.product, doc_type=args.doc_type))
            for chunk in result.chunks:
                print(f"\n[{chunk.score:.4f}] vector #{chunk.vector_rank} · bm25 #{chunk.bm25_rank} · {chunk.ref}")
                print("   " + chunk.text[:300].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
