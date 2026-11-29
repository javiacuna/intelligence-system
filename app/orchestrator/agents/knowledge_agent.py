"""Knowledge agent ("documentalista"): answers from the official documentation through the RAG layer.

Its only tool, search_knowledge_base, runs the hybrid search (vectors + BM25 + RRF) over the product
specs, warranties, store policies and support FAQ. Like the researcher, the artifact it leaves in the state
(KnowledgeFindings) is built from the TOOL RESULTS, not from the LLM's text: what the synthesizer cites is
exactly what the retriever returned, never something the model "remembered".

Pydantic on both sides of the tool: the LLM's arguments are validated against KnowledgeQuery (a bad
doc_type or an empty query is rejected before touching the store), and the result is a KnowledgeResult.
"""

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.prebuilt import create_react_agent

from app.orchestrator.agents.llm import final_text, tool_results, with_fallback
from app.orchestrator.state import Contribution, KnowledgeEvidence, KnowledgeFindings, OrchestratorState, rounds_of
from app.rag.models import KnowledgeQuery, KnowledgeResult

logger = logging.getLogger("orchestrator.knowledge")

AGENT_RECURSION_LIMIT = 10
MAX_EVIDENCE = 10   # fragments kept for the synthesis (the best by score)

KNOWLEDGE_PROMPT = """\
Sos el agente DOCUMENTALISTA de un equipo de análisis de productos. Buscás información en la
documentación oficial con la herramienta search_knowledge_base: fichas técnicas, garantías, políticas de
cambio y devolución de las tiendas (TecnoShop, AudioWorld, MegaStore) y preguntas frecuentes de soporte.

- Hacé una búsqueda por cada tema y producto que te pidan (por ejemplo, "autonomía de la batería" para
  SoundMax Pro y otra para AudioZen X). Usá los filtros product y doc_type cuando sepas cuál corresponde.
- No respondas con conocimiento propio: solo informás lo que devolvió la herramienta.
- Si una búsqueda no trae lo que buscabas, reformulala una vez con otras palabras.
- Terminá con un resumen breve en español: qué encontraste (con el título del documento) y qué NO está
  en la documentación."""


def make_knowledge_tools(knowledge_base: Any | None) -> list[BaseTool]:
    async def search_knowledge_base(query: str, product: str | None = None, doc_type: str | None = None,
                                    top_k: int = 4) -> dict[str, Any]:
        request = KnowledgeQuery(query=query, product=product, doc_type=doc_type, top_k=top_k)
        if knowledge_base is None:
            return KnowledgeResult(query=query, found=False, error="La base de conocimiento no está disponible.").model_dump()
        try:
            return (await knowledge_base.search(request)).model_dump()
        except Exception as e:   # the store is down: the agent sees the error as data and the graph goes on
            logger.warning("knowledge search failed: %s: %s", type(e).__name__, e)
            return KnowledgeResult(query=query, product=product, doc_type=doc_type, found=False,
                                   error=f"La búsqueda en la documentación falló ({type(e).__name__}).").model_dump()

    tool = StructuredTool.from_function(
        coroutine=search_knowledge_base, name="search_knowledge_base", args_schema=KnowledgeQuery,
        description=("Busca en la documentación oficial (fichas técnicas, garantías, políticas de las tiendas y "
                     "preguntas frecuentes). Devuelve fragmentos con su título y sección para citarlos."))
    return [tool]


def merge_knowledge(previous: KnowledgeFindings | None, results: list[tuple[str, dict, Any]], summary: str) -> KnowledgeFindings:
    """Evidence from the tool results, on top of a previous round. A chunk found twice keeps its best score."""
    evidence = {e.chunk_id: e for e in previous.evidence} if previous else {}
    queries = list(previous.queries) if previous else []
    for _, args, result in results:
        if not isinstance(result, dict):
            continue
        filters = " / ".join(v for v in (args.get("product"), args.get("doc_type")) if v)
        queries.append(f"{args.get('query', '')}" + (f" [{filters}]" if filters else ""))
        try:
            parsed = KnowledgeResult.model_validate(result)
        except Exception:
            continue
        for chunk in parsed.chunks:
            current = evidence.get(chunk.chunk_id)
            if current is None or chunk.score > current.score:
                evidence[chunk.chunk_id] = KnowledgeEvidence(ref=chunk.ref, chunk_id=chunk.chunk_id, product=chunk.product,
                                                             doc_type=chunk.doc_type, text=chunk.text, score=chunk.score)
    best = sorted(evidence.values(), key=lambda e: e.score, reverse=True)[:MAX_EVIDENCE]
    return KnowledgeFindings(queries=queries, evidence=best, summary=summary or (previous.summary if previous else ""))


def make_knowledge_node(models: list[Any], knowledge_base: Any | None):
    tools = make_knowledge_tools(knowledge_base)

    async def knowledge_node(state: OrchestratorState) -> dict[str, Any]:
        round_number = rounds_of(state, "knowledge") + 1
        instruction = state["instruction"]
        context = instruction
        if state.get("knowledge") and state["knowledge"].evidence:
            have = "; ".join(e.ref for e in state["knowledge"].evidence[:5])
            context += f"\n\nYa encontraste: {have}. Buscá lo que falta."

        async def run(model):
            agent = create_react_agent(model, tools, prompt=KNOWLEDGE_PROMPT)
            out = await agent.ainvoke({"messages": [HumanMessage(content=context)]},
                                      {"recursion_limit": AGENT_RECURSION_LIMIT})
            return out["messages"]

        try:
            transcript = await with_fallback(models, run, "knowledge")
        except Exception as e:   # the supervisor sees the error and decides
            error = f"{type(e).__name__}: {str(e)[:200]}"
            logger.error("knowledge agent failed: %s", error)
            contribution = Contribution(agent="knowledge", round=round_number, instruction=instruction,
                                        summary="La búsqueda en la documentación falló.", error=error)
            return {"contributions": [contribution],
                    "messages": [AIMessage(content=f"[knowledge] Error: {error}", name="knowledge")]}

        results = tool_results(transcript)
        summary = final_text(transcript)
        knowledge = merge_knowledge(state.get("knowledge"), results, summary)
        contribution = Contribution(
            agent="knowledge", round=round_number, instruction=instruction, summary=summary,
            tools_used=[f"search_knowledge_base({args.get('query', '')}"
                        + "".join(f", {k}={args[k]}" for k in ("product", "doc_type") if args.get(k)) + ")"
                        for _, args, _ in results],
        )
        return {"knowledge": knowledge, "contributions": [contribution],
                "messages": [AIMessage(content=summary, name="knowledge")]}

    return knowledge_node
