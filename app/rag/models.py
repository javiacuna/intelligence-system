"""Pydantic contracts of the RAG layer: chunks, the knowledge tool's input and output, and ingestion reports.

The knowledge agent's tool takes a KnowledgeQuery and returns a KnowledgeResult, so both what the LLM asks
and what the retriever answers are validated (a malformed tool call is rejected before touching the store).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocType = Literal["ficha_tecnica", "garantia", "politica_tienda", "faq"]
DOC_TYPES: tuple[str, ...] = ("ficha_tecnica", "garantia", "politica_tienda", "faq")
GENERAL_PRODUCT = "todos"   # documents that apply to every product (store policies, general FAQ)


class Chunk(BaseModel):
    """A fragment of a knowledge document, with the metadata used to filter and to cite it."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str                     # "<doc_id>::<section>::<n>": stable, so re-ingesting updates in place
    doc_id: str                       # file name without extension
    title: str
    product: str                      # catalog product, or "todos"
    doc_type: DocType
    section: str
    text: str                         # what is embedded and indexed: "Title - Section\n<content>"
    content_hash: str                 # sha256 of text + embedding model: a change triggers re-embedding

    def metadata(self) -> dict[str, str]:
        """Metadata stored next to the vector (only flat strings: Chroma and Pinecone accept them)."""
        return {"doc_id": self.doc_id, "title": self.title, "product": self.product, "doc_type": self.doc_type,
                "section": self.section, "content_hash": self.content_hash}


class KnowledgeQuery(BaseModel):
    """Input of the search_knowledge_base tool (and of KnowledgeBase.search)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=500,
                       description="Qué buscar, en lenguaje natural. Ej.: 'duración de la batería con cancelación de ruido'")
    product: str | None = Field(default=None, description="Producto del catálogo para filtrar (ej. 'SoundMax Pro'). "
                                   "Los documentos generales (políticas de tiendas, FAQ) se incluyen siempre.")
    doc_type: DocType | None = Field(default=None, description="Tipo de documento: ficha_tecnica, garantia, "
                                        "politica_tienda o faq. Vacío = todos.")
    top_k: int = Field(default=4, ge=1, le=8, description="Cuántos fragmentos devolver")


class RetrievedChunk(BaseModel):
    """A chunk returned by the hybrid search, with the evidence of how it was ranked."""

    ref: str = Field(description="Cita para la respuesta, ej. 'Garantía SoundMax Pro › Qué cubre'")
    chunk_id: str
    doc_id: str
    title: str
    product: str
    doc_type: DocType
    section: str
    text: str
    score: float = Field(description="Puntaje de la fusión RRF (más alto = más relevante)")
    vector_rank: int | None = None     # position in the semantic list (None = not there)
    bm25_rank: int | None = None       # position in the lexical list


class KnowledgeResult(BaseModel):
    """Output of the search_knowledge_base tool."""

    query: str
    product: str | None = None
    doc_type: str | None = None
    found: bool
    chunks: list[RetrievedChunk] = []
    error: str | None = None


class IngestReport(BaseModel):
    store: str
    collection: str
    embedding_model: str
    documents: int
    chunks: int
    added: int
    updated: int
    unchanged: int
    deleted: int
    seconds: float
