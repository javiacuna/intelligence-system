"""Embedding models: Gemini (default) or an offline hashing model for tests and demos without an API key.

The SAME model must index and query: its name is part of every chunk's content hash, so switching models
re-embeds everything on the next ingestion instead of mixing incompatible vectors.
"""

import hashlib
import math

from langchain_core.embeddings import Embeddings

from app.rag.text import tokenize


class HashingEmbeddings(Embeddings):
    """Offline "embeddings": a bag of words hashed into `size` buckets and L2-normalized.

    It is not a semantic model (synonyms don't match), but cosine similarity reflects shared words, so the
    vector side of the hybrid search still ranks sensibly without an API key (EMBEDDING_PROVIDER=fake).
    """

    def __init__(self, size: int = 256):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for token in tokenize(text):
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vector[digest % self.size] += 1.0 if (digest >> 64) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def build_embeddings(provider: str, model: str, dimension: int) -> Embeddings:
    """gemini → GoogleGenerativeAIEmbeddings (async: aembed_query / aembed_documents); fake → HashingEmbeddings."""
    if provider == "fake":
        return HashingEmbeddings(size=dimension)
    if provider != "gemini":
        raise ValueError(f"EMBEDDING_PROVIDER must be 'gemini' or 'fake', not {provider!r}")
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # gemini-embedding-001 is trained with Matryoshka representation learning: output_dimensionality keeps
    # the first N dimensions with little quality loss (768 by default: a third of the storage of 3072)
    return GoogleGenerativeAIEmbeddings(model=model, output_dimensionality=dimension)
