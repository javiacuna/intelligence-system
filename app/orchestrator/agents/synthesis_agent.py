"""Synthesis agent: writes the final answer for the user from the validated artifacts.

It receives the user's question (and the previous turns of the conversation, to resolve references), the
STRUCTURED results (not the agents' conversations) and the documentation fragments numbered for citing.
It has no tools: it cannot search or compute, only explain what the specialists already established.
"""

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.orchestrator.agents.llm import with_fallback
from app.orchestrator.data.sources import PRODUCTS
from app.orchestrator.intent import unknown_products
from app.orchestrator.state import Contribution, OrchestratorState, rounds_of

logger = logging.getLogger("orchestrator.synthesizer")

SYNTHESIS_PROMPT = """\
Sos el agente de SÍNTESIS. Redactás la respuesta final para el usuario, en español, a partir de los
resultados ya validados del equipo.

Reglas:
1. Usá SOLO los datos del bloque RESULTADOS. No inventes números, productos ni características.
2. Respondé exactamente lo que pidió el usuario en la PREGUNTA ACTUAL, en el orden en que lo pidió. Si hay
   CONVERSACIÓN PREVIA, usala solo para entender a qué se refiere ("¿y la garantía?" = la del producto del
   que se venía hablando).
3. Las especificaciones, garantías, políticas de las tiendas y soluciones de soporte salen SOLO del bloque
   "documentacion". Citá cada dato con el número de su fragmento entre corchetes, por ejemplo [2].
4. Las opiniones, puntajes y precios salen SOLO del bloque "analisis".
5. Mostrá los montos en pesos con separador de miles (por ejemplo $182.000) y los puntajes con un decimal.
6. Si falta información (un producto que no está o un dato que la documentación no tiene), decilo
   explícitamente en lugar de suponer. Si preguntan por un producto de "productos_fuera_del_catalogo",
   aclará que no tenés datos ni documentación de él, nombrá los productos del "catalogo" y NO uses datos de
   otro producto para responder sobre ese.
7. Si hay una tensión en los datos (por ejemplo, el mejor valorado no resiste el sudor), explicala.
8. Máximo 14 líneas. Si el pedido era una elección, cerrá con una recomendación justificada en una oración.
9. Si citaste documentación, terminá con una línea "Fuentes:" con los fragmentos usados: [n] título › sección."""


def results_block(state: OrchestratorState) -> str:
    """Compact, structured context for the synthesis (no raw reviews, no agent chatter)."""
    research, analysis, knowledge = state.get("research"), state.get("analysis"), state.get("knowledge")
    payload = {
        "productos_no_encontrados": [p.product for p in research.products if not p.found] if research else [],
        "productos_fuera_del_catalogo": unknown_products(state["task"]),
        "catalogo": list(PRODUCTS),
        "analisis": [p.model_dump(exclude_none=True) for p in analysis.products] if analysis else [],
        "interpretacion_del_analista": analysis.summary if analysis else "",
        "documentacion": [{"n": n, "fuente": e.ref, "texto": e.text}
                          for n, e in enumerate(knowledge.evidence, start=1)] if knowledge else [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def make_synthesis_node(models: list[Any]):
    async def synthesis_node(state: OrchestratorState) -> dict[str, Any]:
        round_number = rounds_of(state, "synthesizer") + 1
        instruction = state["instruction"]
        history = f"CONVERSACIÓN PREVIA:\n{state['context']}\n\n" if state.get("context") else ""
        messages = [SystemMessage(content=SYNTHESIS_PROMPT),
                    HumanMessage(content=f"{history}PREGUNTA ACTUAL:\n{state['task']}\n\nINDICACIÓN DEL SUPERVISOR:\n"
                                         f"{instruction}\n\nRESULTADOS:\n{results_block(state)}")]
        try:
            response = await with_fallback(models, lambda m: m.ainvoke(messages), "synthesizer")
            answer, error = response.text.strip(), None
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
            logger.error("synthesizer failed: %s", error)
            answer = "No se pudo generar la respuesta final. Datos disponibles:\n" + results_block(state)

        contribution = Contribution(agent="synthesizer", round=round_number, instruction=instruction,
                                    summary=answer[:300], error=error)
        return {"final_answer": answer, "contributions": [contribution],
                "messages": [AIMessage(content=answer, name="synthesizer")]}

    return synthesis_node
