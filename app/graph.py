"""Task graph: the module 6 orchestrator wrapped with risk control, human approval and delivery.

    START → assess_risk ─┬─(critical)──→ approve_execution ──(approved)──┐
                         │                       └──(rejected)──→ END     │
                         └─(not critical)───────────────────────→ run_orchestrator
                                                                          │
                       END ←──(no deliver_to)─────────────────────────────┤
                       END ←──(rejected)── approve_delivery ←─(deliver_to)┘
                                                └──(approved)──→ send_report → END

- run_orchestrator runs the multi-agent graph (supervisor + researcher + analyst + knowledge + synthesizer) as a
  SUBGRAPH: it inherits the Redis checkpointer, so every step of every agent is checkpointed too.
- CONVERSATIONS: the thread_id is the conversation_id. Every question of a conversation is a new run on the
  same thread, so the state keeps the `turns` of the conversation (in Redis, through the checkpointer): a
  follow-up ("¿y la garantía?") reaches the agents with the previous turns as context, and the conversation
  survives a restart of the API. The per-turn fields (risk, answer, outcome...) are reset by assess_risk.
- The graph is compiled ONCE and shared by every job: different conversations are different threads.
"""

import json
import logging
import operator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from redis import asyncio as aioredis

from app.config import Settings
from app.hitl import assess_risk, make_approval_node, route_after_delivery_approval, route_after_execution_approval
from app.orchestrator.data.sources import products_mentioned
from app.orchestrator.graph import GRAPH_RECURSION_LIMIT, initial_state
from app.orchestrator.graph import build_graph as build_orchestrator

logger = logging.getLogger("app.graph")

OUTBOX_KEY = "outbox"   # the simulated email server: sent reports are appended here


class TaskState(TypedDict, total=False):
    # Per turn (reset by assess_risk at the start of every question)
    job_id: str
    task: str                                               # the current question
    deliver_to: str | None
    risk: dict[str, Any]
    final_answer: str | None
    flow: list[str]
    products: list[dict[str, Any]]
    sources: list[str]                                      # documentation fragments the answer is based on
    delivered_to: str | None
    outcome: Literal["completed", "rejected", "not_delivered"] | None
    # Whole conversation (append-only)
    approvals: Annotated[list[dict[str, Any]], operator.add]   # every human decision, in order (audit trail)
    turns: Annotated[list[dict[str, Any]], operator.add]       # {job_id, question, answer, at} per answered turn


def conversation_context(turns: list[dict[str, Any]], last: int) -> str:
    """The previous turns as text for the agents (answers trimmed: they only need to resolve references)."""
    lines = []
    for turn in turns[-last:] if last > 0 else []:
        answer = " ".join((turn.get("answer") or "").split())
        lines.append(f"- Usuario: {turn['question']}\n  Respuesta: {answer[:400]}")
    return "\n".join(lines)


def build_task_graph(checkpointer: BaseCheckpointSaver, redis: aioredis.Redis, settings: Settings,
                     orchestrator: CompiledStateGraph | None = None, knowledge_base: Any | None = None) -> CompiledStateGraph:
    orchestrator = orchestrator or build_orchestrator(knowledge_base=knowledge_base)

    async def assess(state: TaskState) -> dict[str, Any]:
        """Starts a turn: resets the per-turn fields and applies the deterministic risk policy (hitl.py).
        A follow-up without products ("¿y la garantía?") is assessed with the products of the previous turn."""
        question = state["task"]
        turns = state.get("turns") or []
        if not products_mentioned(question) and turns:
            question = f"{question} ({turns[-1]['question']})"
        risk = assess_risk(question, state.get("deliver_to"), settings)
        return {"risk": risk.model_dump(), "final_answer": None, "flow": [], "products": [], "sources": [],
                "delivered_to": None, "outcome": None}

    async def run_orchestrator(state: TaskState) -> dict[str, Any]:
        """Runs the multi-agent system with the conversation as context; keeps only plain, serializable results."""
        context = conversation_context(state.get("turns") or [], settings.conversation_context_turns)
        try:
            final = await orchestrator.ainvoke(initial_state(state["task"], context), {"recursion_limit": GRAPH_RECURSION_LIMIT})
        except GraphRecursionError:
            logger.error("orchestrator recursion limit reached")
            final = {"final_answer": "Se alcanzó el límite de pasos sin una respuesta final.", "decisions": []}
        analysis, knowledge = final.get("analysis"), final.get("knowledge")
        products = [{"product": p.product, "avg_rating": p.avg_rating, "sentiment_score": p.sentiment_score,
                     "avg_price": p.avg_price, "best_store": p.best_store} for p in analysis.products] if analysis else []
        answer = final.get("final_answer")
        turn = {"job_id": state.get("job_id"), "question": state["task"], "answer": answer,
                "at": datetime.now(UTC).isoformat(timespec="seconds")}
        return {"final_answer": answer, "flow": [d.next_agent for d in final.get("decisions", [])],
                "products": products, "sources": [e.ref for e in knowledge.evidence] if knowledge else [],
                "outcome": "completed", "turns": [turn]}

    async def send_report(state: TaskState, config: RunnableConfig) -> dict[str, Any]:
        """The side effect (simulated email): only reachable after a human approved the draft."""
        message = {"job_id": state.get("job_id"), "conversation_id": config["configurable"]["thread_id"],
                   "to": state["deliver_to"],
                   "subject": "Informe de productos", "body": state.get("final_answer"),
                   "sent_at": datetime.now(UTC).isoformat(timespec="seconds")}
        await redis.rpush(OUTBOX_KEY, json.dumps(message, ensure_ascii=False))
        logger.info("report sent to %s", state["deliver_to"])
        return {"delivered_to": state["deliver_to"], "outcome": "completed"}

    def route_after_risk(state: TaskState) -> str:
        return "approve_execution" if state["risk"]["critical"] else "run_orchestrator"

    def route_after_orchestrator(state: TaskState) -> str:
        return "approve_delivery" if state.get("deliver_to") else END

    builder = StateGraph(TaskState)
    builder.add_node("assess_risk", assess)
    builder.add_node("approve_execution", make_approval_node("execution"))
    builder.add_node("run_orchestrator", run_orchestrator)
    builder.add_node("approve_delivery", make_approval_node("delivery"))
    builder.add_node("send_report", send_report)

    builder.add_edge(START, "assess_risk")
    builder.add_conditional_edges("assess_risk", route_after_risk, ["approve_execution", "run_orchestrator"])
    builder.add_conditional_edges("approve_execution", route_after_execution_approval, ["run_orchestrator", END])
    builder.add_conditional_edges("run_orchestrator", route_after_orchestrator, ["approve_delivery", END])
    builder.add_conditional_edges("approve_delivery", route_after_delivery_approval, ["send_report", END])
    builder.add_edge("send_report", END)
    return builder.compile(checkpointer=checkpointer)
