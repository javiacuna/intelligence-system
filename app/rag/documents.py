"""Loads the knowledge documents (Markdown with front matter) and splits them into chunks.

Chunking strategy (the same in the ingestion and at startup, so the IDs always match):
1. By SECTION (## headers): a chunk never mixes two topics, e.g. "what the warranty covers" and "what it doesn't".
2. Long sections are split again: 1200 characters (≈ 300 tokens), with 150 of overlap. Measured in characters,
   not with tiktoken: tiktoken downloads its vocabulary from the internet the first time, a hidden network
   dependency for a container that only needs to split text.
3. Every chunk starts with "Title - Section": a contextual header that helps both the embeddings and BM25
   (the fragment "12 meses" alone doesn't say WHICH product's warranty it is).
4. In general documents ("todos"), a section that names a product is tagged with that product, so the
   product filter finds it (the FAQ section "SoundMax Pro: se desconectan..." belongs to the SoundMax Pro).
"""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.orchestrator.data.sources import products_mentioned
from app.rag.models import DOC_TYPES, GENERAL_PRODUCT, Chunk

CHUNK_CHARS = 1200      # ≈ 300 tokens (Spanish averages ~4 characters per token)
CHUNK_OVERLAP = 150


class DocumentError(ValueError):
    """A knowledge document is malformed (missing front matter or invalid metadata)."""


@lru_cache(maxsize=1)
def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP,
                                          separators=["\n\n", "\n", ". ", " ", ""])


def parse_front_matter(raw: str, name: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.DOTALL)
    if not match:
        raise DocumentError(f"{name}: falta el encabezado --- title/product/doc_type ---")
    meta = dict(line.split(":", 1) for line in match.group(1).splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    missing = {"title", "product", "doc_type"} - set(meta)
    if missing:
        raise DocumentError(f"{name}: faltan campos en el encabezado: {sorted(missing)}")
    if meta["doc_type"] not in DOC_TYPES:
        raise DocumentError(f"{name}: doc_type '{meta['doc_type']}' inválido (opciones: {', '.join(DOC_TYPES)})")
    return meta, match.group(2)


def split_sections(body: str) -> list[tuple[str, str]]:
    """[(section title, text)] by ## headers. Text before the first ## is the "Introducción"."""
    sections, title, lines = [], "Introducción", []
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif not line.startswith("# "):
            lines.append(line)
    sections.append((title, "\n".join(lines).strip()))
    return [(t, text) for t, text in sections if text]


def slug(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60]


def chunk_document(path: Path, embedding_model: str) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"), path.name)
    chunks = []
    for section, text in split_sections(body):
        product = meta["product"]
        if product == GENERAL_PRODUCT:
            named = products_mentioned(section)
            product = named[0] if len(named) == 1 else GENERAL_PRODUCT
        for n, piece in enumerate(_splitter().split_text(text)):
            content = f"{meta['title']} - {section}\n{piece}"
            digest = hashlib.sha256(f"{embedding_model}\n{content}".encode()).hexdigest()[:16]
            chunks.append(Chunk(chunk_id=f"{path.stem}::{slug(section)}::{n}", doc_id=path.stem, title=meta["title"],
                                product=product, doc_type=meta["doc_type"], section=section, text=content,
                                content_hash=digest))
    return chunks


def load_chunks(knowledge_dir: Path, embedding_model: str) -> list[Chunk]:
    """Every chunk of every .md file in the folder, in a stable order."""
    files = sorted(knowledge_dir.glob("*.md"))
    if not files:
        raise DocumentError(f"No hay documentos .md en {knowledge_dir}")
    return [chunk for path in files for chunk in chunk_document(path, embedding_model)]
