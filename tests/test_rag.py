"""RAG layer: chunking, Spanish tokenization, hybrid retrieval, incremental ingestion and the agent's tool.

Everything offline: the real documents of knowledge/, the deterministic HashingEmbeddings and the in-memory
store (the same VectorStore protocol as Chroma and Pinecone). A Chroma server is used only if CHROMA_TEST_URL
is set (see the last test)."""

import os
import shutil

import fakeredis
import pytest
from pydantic import ValidationError

from app.config import BASE_DIR
from app.orchestrator.agents.knowledge_agent import make_knowledge_tools, merge_knowledge
from app.orchestrator.intent import classify, requested_products
from app.rag.documents import DocumentError, chunk_document, load_chunks, parse_front_matter
from app.rag.embeddings import HashingEmbeddings
from app.rag.ingest import ingest, manifest_key
from app.rag.models import KnowledgeQuery
from app.rag.retriever import KnowledgeBase
from app.rag.stores import MemoryStore, matches
from app.rag.text import stem, tokenize

KNOWLEDGE = BASE_DIR / "knowledge"


@pytest.fixture
async def kb() -> KnowledgeBase:
    chunks = load_chunks(KNOWLEDGE, "hashing")
    embeddings = HashingEmbeddings(256)
    store = MemoryStore("test")
    await store.upsert(chunks, await embeddings.aembed_documents([c.text for c in chunks]))
    return KnowledgeBase(store, embeddings, chunks, "hashing")


# ------------------------------------------------------------------ documents and chunking
def test_every_document_has_valid_front_matter():
    for path in KNOWLEDGE.glob("*.md"):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"), path.name)
        assert {"title", "product", "doc_type"} <= meta.keys() and body.strip()


def test_missing_front_matter_is_an_error():
    with pytest.raises(DocumentError):
        parse_front_matter("# Sin metadatos\n\ntexto", "roto.md")


def test_chunks_carry_context_and_metadata():
    chunks = chunk_document(KNOWLEDGE / "ficha-audiozen-x.md", "hashing")
    assert chunks and all(c.product == "AudioZen X" and c.doc_type == "ficha_tecnica" for c in chunks)
    assert all(c.text.startswith(c.title) for c in chunks)            # contextual header: "Title - Section"
    assert all(len(c.text) <= 1400 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)           # stable, unique ids


def test_content_hash_depends_on_the_embedding_model():
    a = chunk_document(KNOWLEDGE / "faq-soporte.md", "model-a")[0]
    b = chunk_document(KNOWLEDGE / "faq-soporte.md", "model-b")[0]
    assert a.chunk_id == b.chunk_id and a.content_hash != b.content_hash   # changing the model re-embeds


def test_spanish_tokenization():
    assert tokenize("¿La GARANTÍA cubre las bisagras?") == ["garantia", "cubre", "bisagra"]
    assert stem("auriculares") == stem("auricular") and stem("devoluciones") == "devolucion"
    assert "ipx4" in tokenize("Resistencia IPX4")


def test_general_documents_match_every_product_filter():
    assert matches({"product": "todos", "doc_type": "politica_tienda"}, {"product": "AudioZen X"})
    assert not matches({"product": "BassBoom 3"}, {"product": "AudioZen X"})


# ------------------------------------------------------------------ hybrid retrieval
async def test_exact_terms_are_found(kb):
    result = await kb.search(KnowledgeQuery(query="¿qué significa IPX4?", top_k=3))
    assert result.found and "IPX4" in result.chunks[0].text


async def test_filters_restrict_the_results(kb):
    result = await kb.search(KnowledgeQuery(query="cuántos meses de garantía", product="AudioZen X",
                                            doc_type="garantia"))
    assert result.found and {c.product for c in result.chunks} == {"AudioZen X"}
    assert {c.doc_type for c in result.chunks} == {"garantia"}


async def test_store_policies_apply_to_any_product(kb):
    result = await kb.search(KnowledgeQuery(query="plazo de devolución en AudioWorld", product="SoundMax Pro"))
    assert any(c.product == "todos" and "AudioWorld" in c.text for c in result.chunks)


async def test_results_say_which_ranking_found_them(kb):
    result = await kb.search(KnowledgeQuery(query="firmware 2.1.4 desconexiones", top_k=4))
    top = result.chunks[0]
    assert "2.1.4" in top.text and top.bm25_rank is not None and top.ref.startswith(top.title)


async def test_vector_failure_falls_back_to_bm25(kb):
    class Broken(MemoryStore):
        async def query(self, *args, **kwargs):
            raise ConnectionError("store down")

    kb.store = Broken("test")
    result = await kb.search(KnowledgeQuery(query="batería SoundMax Pro"))
    assert result.found and all(c.vector_rank is None for c in result.chunks)


async def test_nothing_relevant_is_reported(kb):
    result = await kb.search(KnowledgeQuery(query="zzzz qqqq", product="AudioZen X"))
    assert result.found is False or all(c.bm25_rank is None for c in result.chunks)


# ------------------------------------------------------------------ Pydantic contracts
def test_knowledge_query_validation():
    with pytest.raises(ValidationError):
        KnowledgeQuery(query="ok")                                  # too short
    with pytest.raises(ValidationError):
        KnowledgeQuery(query="garantía", doc_type="folleto")       # not a known doc_type
    with pytest.raises(ValidationError):
        KnowledgeQuery(query="garantía", top_k=50)
    with pytest.raises(ValidationError):
        KnowledgeQuery(query="garantía", inventado=True)           # extra="forbid"


async def test_tool_validates_the_llm_arguments(kb):
    tool = make_knowledge_tools(kb)[0]
    with pytest.raises(ValidationError):
        await tool.ainvoke({"query": "garantía", "doc_type": "folleto"})
    result = await tool.ainvoke({"query": "garantía de las bisagras", "product": "AudioZen X"})
    assert result["found"] and result["chunks"][0]["product"] == "AudioZen X"


async def test_tool_without_knowledge_base_returns_an_error_as_data():
    result = await make_knowledge_tools(None)[0].ainvoke({"query": "garantía"})
    assert result["found"] is False and result["error"]


async def test_merge_keeps_the_best_score_once(kb):
    found = (await kb.search(KnowledgeQuery(query="batería SoundMax Pro"))).model_dump()
    results = [("search_knowledge_base", {"query": "batería"}, found)] * 2
    merged = merge_knowledge(None, results, "resumen")
    assert len({e.chunk_id for e in merged.evidence}) == len(merged.evidence) and len(merged.queries) == 2


# ------------------------------------------------------------------ intent
@pytest.mark.parametrize("question, market, knowledge", [
    ("¿Cuánto dura la batería de los SoundMax Pro?", False, True),
    ("¿Qué opinan de los AudioZen X y cuánto cuestan?", True, False),
    ("¿Cuál conviene para el gimnasio y qué garantía tiene?", True, True),
    ("Hablame de los BassBoom 3", True, False),                 # nothing matches: market (default)
])
def test_intent(question, market, knowledge):
    needs = classify(question)
    assert (needs.market, needs.knowledge) == (market, knowledge)


def test_follow_up_products_come_from_the_context():
    assert requested_products("¿y la garantía?", "Usuario: batería de los AudioZen X") == ["AudioZen X"]


# ------------------------------------------------------------------ incremental ingestion
async def test_ingestion_is_incremental(tmp_path):
    folder = tmp_path / "knowledge"
    shutil.copytree(KNOWLEDGE, folder)
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    store, embeddings = MemoryStore("test"), HashingEmbeddings(64)

    first = await ingest(store, embeddings, redis, folder, "hashing")
    assert first.added == first.chunks == await store.count() and first.unchanged == 0

    second = await ingest(store, embeddings, redis, folder, "hashing")
    assert second.added == second.updated == second.deleted == 0 and second.unchanged == first.chunks

    faq = folder / "faq-soporte.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("2.1.4", "2.2.0"), encoding="utf-8")
    (folder / "garantia-bassboom-3.md").unlink()
    third = await ingest(store, embeddings, redis, folder, "hashing")
    assert third.updated >= 1 and third.deleted >= 1 and third.added == 0
    assert await store.count() == third.chunks == await redis.hlen(manifest_key(store))
    await redis.aclose()


async def test_empty_store_is_reindexed(tmp_path):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    embeddings = HashingEmbeddings(64)
    await ingest(MemoryStore("test"), embeddings, redis, KNOWLEDGE, "hashing")
    fresh = MemoryStore("test")                                   # the volume was deleted, the manifest was not
    report = await ingest(fresh, embeddings, redis, KNOWLEDGE, "hashing")
    assert report.added == report.chunks == await fresh.count()
    await redis.aclose()


# ------------------------------------------------------------------ a real Chroma server (optional)
@pytest.mark.skipif(not os.getenv("CHROMA_TEST_URL"), reason="set CHROMA_TEST_URL=http://localhost:8001 to run it")
async def test_chroma_store_roundtrip():
    from app.rag.stores import ChromaStore

    store = await ChromaStore.connect(os.environ["CHROMA_TEST_URL"], "pytest-roundtrip")
    try:
        chunks = load_chunks(KNOWLEDGE, "hashing")
        embeddings = HashingEmbeddings(64)
        await store.upsert(chunks, await embeddings.aembed_documents([c.text for c in chunks]))
        assert await store.count() == len(chunks)
        hits = await store.query(await embeddings.aembed_query("garantía bisagras"), 5,
                                 {"product": "AudioZen X", "doc_type": "garantia"})
        assert hits and all(cid.startswith("garantia-audiozen-x") for cid, _ in hits)
        await store.delete([c.chunk_id for c in chunks])
        assert await store.count() == 0
    finally:
        await store.close()
