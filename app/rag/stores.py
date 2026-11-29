"""Vector stores behind one async interface: memory (tests), Chroma (local, default) and Pinecone (cloud).

    VECTOR_STORE=chroma    → Chroma server over HTTP (chromadb.AsyncHttpClient): `docker compose` runs it
    VECTOR_STORE=pinecone  → Pinecone serverless (AsyncPinecone, SDK ≥ 8): the index is created if missing
    VECTOR_STORE=memory    → in-process, for tests and the offline demo

Every call is async (no sync SDK inside an `async def`). The stores only keep vectors + flat metadata for
filtering: the text of each chunk comes from the documents on disk (see retriever.py), so the IDs are the
contract between the ingestion and the search.
"""

import logging
import math
from typing import Any, Protocol

from app.rag.models import GENERAL_PRODUCT, Chunk

logger = logging.getLogger("app.rag.stores")

Filter = dict[str, str]   # {"product": "SoundMax Pro", "doc_type": "garantia"}: equality on metadata


class VectorStore(Protocol):
    name: str
    collection: str

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...
    async def query(self, vector: list[float], k: int, where: Filter | None = None) -> list[tuple[str, float]]: ...
    async def delete(self, ids: list[str]) -> None: ...
    async def count(self) -> int: ...
    async def close(self) -> None: ...


def product_values(product: str) -> list[str]:
    """A product filter also accepts the general documents (store policies, general FAQ)."""
    return [product, GENERAL_PRODUCT]


def matches(metadata: dict[str, Any], where: Filter | None) -> bool:
    if not where:
        return True
    if "product" in where and metadata.get("product") not in product_values(where["product"]):
        return False
    return all(metadata.get(k) == v for k, v in where.items() if k != "product")


# --------------------------------------------------------------------------- memory
class MemoryStore:
    """Cosine similarity over a dict. Same interface and filter semantics as the real stores."""

    name = "memory"

    def __init__(self, collection: str = "knowledge"):
        self.collection = collection
        self._items: dict[str, tuple[list[float], dict[str, Any]]] = {}

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._items[chunk.chunk_id] = (vector, chunk.metadata())

    async def query(self, vector: list[float], k: int, where: Filter | None = None) -> list[tuple[str, float]]:
        def cosine(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
            return dot / norm if norm else 0.0

        scored = [(cid, cosine(vector, v)) for cid, (v, meta) in self._items.items() if matches(meta, where)]
        return sorted(scored, key=lambda item: item[1], reverse=True)[:k]

    async def delete(self, ids: list[str]) -> None:
        for cid in ids:
            self._items.pop(cid, None)

    async def count(self) -> int:
        return len(self._items)

    async def close(self) -> None:
        pass


# --------------------------------------------------------------------------- Chroma
class ChromaStore:
    """Chroma server through its async HTTP client. Cosine space, metadata filters with $in / $and."""

    name = "chroma"

    def __init__(self, client: Any, collection: Any):
        self._client = client
        self._collection = collection
        self.collection = collection.name

    @classmethod
    async def connect(cls, url: str, collection: str) -> "ChromaStore":
        from urllib.parse import urlparse

        import chromadb

        parsed = urlparse(url)
        client = await chromadb.AsyncHttpClient(host=parsed.hostname or "localhost", port=parsed.port or 8000,
                                                ssl=parsed.scheme == "https")
        col = await client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        return cls(client, col)

    @staticmethod
    def _where(where: Filter | None) -> dict[str, Any] | None:
        if not where:
            return None
        clauses = [{"product": {"$in": product_values(v)}} if k == "product" else {k: v} for k, v in where.items()]
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        await self._collection.upsert(ids=[c.chunk_id for c in chunks], embeddings=vectors,
                                      documents=[c.text for c in chunks], metadatas=[c.metadata() for c in chunks])

    async def query(self, vector: list[float], k: int, where: Filter | None = None) -> list[tuple[str, float]]:
        result = await self._collection.query(query_embeddings=[vector], n_results=k, where=self._where(where),
                                              include=["distances"])
        # Chroma returns cosine DISTANCE (0 = identical): similarity = 1 - distance
        return [(cid, 1 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]

    async def delete(self, ids: list[str]) -> None:
        if ids:
            await self._collection.delete(ids=ids)

    async def count(self) -> int:
        return await self._collection.count()

    async def close(self) -> None:
        pass   # the async HTTP client has no explicit close; its session ends with the process


# --------------------------------------------------------------------------- Pinecone
class PineconeStore:
    """Pinecone serverless with the native async client. The text travels in the metadata too."""

    name = "pinecone"

    def __init__(self, client: Any, index: Any, collection: str, namespace: str):
        self._client = client
        self._index = index
        self.collection = collection
        self.namespace = namespace

    @classmethod
    async def connect(cls, api_key: str, index_name: str, namespace: str, dimension: int,
                      cloud: str = "aws", region: str = "us-east-1") -> "PineconeStore":
        from pinecone import AsyncPinecone, ServerlessSpec

        client = AsyncPinecone(api_key=api_key)
        if not await client.has_index(index_name):
            logger.info("creating Pinecone index %s (%d dimensions, cosine)", index_name, dimension)
            await client.create_index(name=index_name, dimension=dimension, metric="cosine",
                                      spec=ServerlessSpec(cloud=cloud, region=region))
        description = await client.describe_index(index_name)
        if description.dimension != dimension:
            raise ValueError(f"the Pinecone index {index_name} has {description.dimension} dimensions and "
                             f"EMBEDDING_DIMENSION is {dimension}: use another index or change the dimension")
        return cls(client, await client.index(host=description.host), index_name, namespace)

    @staticmethod
    def _filter(where: Filter | None) -> dict[str, Any] | None:
        if not where:
            return None
        return {k: ({"$in": product_values(v)} if k == "product" else {"$eq": v}) for k, v in where.items()}

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        items = [{"id": c.chunk_id, "values": v, "metadata": {**c.metadata(), "text": c.text}}
                 for c, v in zip(chunks, vectors, strict=True)]
        await self._index.upsert(vectors=items, namespace=self.namespace, batch_size=100, show_progress=False)

    async def query(self, vector: list[float], k: int, where: Filter | None = None) -> list[tuple[str, float]]:
        response = await self._index.query(vector=vector, top_k=k, namespace=self.namespace,
                                           filter=self._filter(where))
        return [(match.id, float(match.score)) for match in response.matches]

    async def delete(self, ids: list[str]) -> None:
        if ids:
            await self._index.delete(ids=ids, namespace=self.namespace)

    async def count(self) -> int:
        stats = await self._index.describe_index_stats()
        namespace = (stats.namespaces or {}).get(self.namespace)
        return int(namespace.vector_count) if namespace else 0

    async def close(self) -> None:
        await self._index.close()
        await self._client.close()
