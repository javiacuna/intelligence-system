"""Tests of the orchestrator with scripted models (no API key needed)."""

import asyncio
import itertools
import sys
import time
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.orchestrator.data.sources as sources  # noqa: E402
from app.orchestrator.agents.analyst_agent import make_analyst_tools, review_polarity  # noqa: E402
from app.orchestrator.agents.fake_llm import fake_models  # noqa: E402
from app.orchestrator.agents.research_agent import merge_findings, search_reviews  # noqa: E402
from app.orchestrator.graph import StateOwnershipError, build_graph, guarded, initial_state, run_task  # noqa: E402
from app.orchestrator.state import ProductFindings, ResearchFindings, Review  # noqa: E402
from app.orchestrator.supervisor import MAX_ROUNDS, MAX_STEPS, RouteDecision, evaluate_rubric  # noqa: E402

TASK = "Compará SoundMax Pro y AudioZen X: sentimiento, precio promedio y recomendación."


@pytest.fixture(autouse=True)
def no_latency(monkeypatch):
    monkeypatch.setattr(sources, "LATENCY_SECONDS", 0)


# ---------------------------------------------------------------- scripted models
class ScriptedWorker(GenericFakeChatModel):
    """Worker model: returns the scripted AIMessages in order (tool calls or final texts)."""

    def bind_tools(self, tools, **kwargs):
        return self


class ScriptedSupervisor:
    """Stands in for model.with_structured_output(RouteDecision)."""

    def __init__(self, *choices, fail=False):
        self.choices = itertools.chain(choices, itertools.repeat(choices[-1] if choices else None))
        self.fail = fail
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.fail:
            raise ConnectionError("503 overloaded")
        name, instruction = next(self.choices)
        return RouteDecision(next_agent=name, instruction=instruction, reason="test")


def calls(*pairs):
    return AIMessage(content="", tool_calls=[{"name": n, "args": {"product": p}, "id": f"{n}-{p}-{i}"}
                                             for i, (n, p) in enumerate(pairs)])


def text(t):
    return AIMessage(content=t)


RESEARCH_BOTH = [calls(("search_reviews", "SoundMax Pro"), ("search_prices", "SoundMax Pro"),
                       ("search_reviews", "AudioZen X"), ("search_prices", "AudioZen X")),
                 text("Encontré 6 reseñas y 3 precios de cada producto.")]
ANALYSIS_BOTH = [calls(("analyze_sentiment", "SoundMax Pro"), ("compute_statistics", "SoundMax Pro"),
                       ("analyze_sentiment", "AudioZen X"), ("compute_statistics", "AudioZen X")),
                 text("SoundMax Pro tiene mejor percepción; AudioZen X es más barato.")]
SYNTHESIS = [text("Respuesta final: conviene SoundMax Pro.")]


def run(supervisor, worker_messages, task=TASK):
    app = build_graph([supervisor], [ScriptedWorker(messages=iter(worker_messages))])
    return asyncio.run(run_task(app, task, verbose=False))


# ---------------------------------------------------------------- end-to-end flows
def test_happy_path_researcher_analyst_synthesizer():
    supervisor = ScriptedSupervisor(("researcher", "Buscá ambos"), ("analyst", "Analizá ambos"),
                                    ("synthesizer", "Respondé"), ("FINISH", ""))
    state = run(supervisor, RESEARCH_BOTH + ANALYSIS_BOTH + SYNTHESIS)
    assert [d.next_agent for d in state["decisions"]] == ["researcher", "analyst", "synthesizer", "FINISH"]
    assert [c.agent for c in state["contributions"]] == ["researcher", "analyst", "synthesizer"]
    assert state["final_answer"] == "Respuesta final: conviene SoundMax Pro."
    assert all(state["decisions"][-1].rubric.values())                       # validated before END
    soundmax = state["analysis"].get("SoundMax Pro")
    assert soundmax.avg_rating == 4.17 and soundmax.avg_price == 182000 and soundmax.review_count == 6


def test_incomplete_research_is_refined_before_analysis():
    # Round 1 only covers SoundMax Pro. The LLM wants to go to the analyst, the rubric sends it back.
    supervisor = ScriptedSupervisor(("researcher", "Buscá"), ("analyst", "Analizá"), ("analyst", "Analizá"),
                                    ("synthesizer", "Respondé"), ("FINISH", ""))
    worker = [calls(("search_reviews", "SoundMax Pro"), ("search_prices", "SoundMax Pro")), text("Solo SoundMax."),
              calls(("search_reviews", "AudioZen X"), ("search_prices", "AudioZen X")), text("Ahora AudioZen."),
              *ANALYSIS_BOTH, *SYNTHESIS]
    state = run(supervisor, worker)
    flow = [d.next_agent for d in state["decisions"]]
    assert flow[:3] == ["researcher", "researcher", "analyst"]
    second = state["decisions"][1]
    assert second.overridden and "AudioZen X" in second.instruction           # tells WHAT to refine
    assert [c.round for c in state["contributions"] if c.agent == "researcher"] == [1, 2]
    assert {p.product for p in state["research"].products if p.found} == {"SoundMax Pro", "AudioZen X"}  # merged


def test_finish_without_final_answer_is_not_allowed():
    supervisor = ScriptedSupervisor(("researcher", "Buscá"), ("FINISH", ""))
    state = run(supervisor, RESEARCH_BOTH + ANALYSIS_BOTH + SYNTHESIS)
    assert state["decisions"][1].overridden and state["decisions"][1].next_agent == "analyst"
    assert state["final_answer"] and state["decisions"][-1].next_agent == "FINISH"


def test_infinite_supervisor_is_stopped():
    # The LLM always asks for more research and the researcher never finds anything useful
    supervisor = ScriptedSupervisor(("researcher", "Buscá otra vez"))
    worker = [text("No encontré nada.")] * 50
    state = run(supervisor, worker)
    assert sum(c.agent == "researcher" for c in state["contributions"]) == MAX_ROUNDS   # refinement budget
    assert state["final_answer"] and len(state["decisions"]) <= MAX_STEPS
    assert state["decisions"][-1].next_agent == "FINISH"


def test_supervisor_llm_failure_falls_back_to_the_rubric_plan():
    state = run(ScriptedSupervisor(fail=True), RESEARCH_BOTH + ANALYSIS_BOTH + SYNTHESIS)
    assert [d.next_agent for d in state["decisions"]] == ["researcher", "analyst", "synthesizer", "FINISH"]
    assert "plan determinístico" in state["decisions"][0].reason


def test_specialist_failure_does_not_stop_the_graph():
    class Broken(ScriptedWorker):
        async def _agenerate(self, *args, **kwargs):
            raise ConnectionError("503")

    app = build_graph([ScriptedSupervisor(("researcher", "Buscá"))], [Broken(messages=iter([]))])
    state = asyncio.run(run_task(app, TASK, verbose=False))
    assert any(c.error for c in state["contributions"])
    assert state["final_answer"]                                              # still answers (with limitations)


def test_unknown_product_is_reported_not_invented():
    # The LLM wants to research a product that is not in the catalog: the guard skips it (no tool calls, no
    # tokens) and the synthesizer says there is no data about it
    supervisor = ScriptedSupervisor(("researcher", "Buscá"), ("FINISH", ""))
    worker = [text("No hay datos de Zumbador 9000.")]
    state = run(supervisor, worker, task="¿Qué opinan del Zumbador 9000?")
    assert state["decisions"][0].overridden and state["decisions"][0].next_agent == "synthesizer"
    assert state["research"] is None and "No hay datos" in state["final_answer"]


# ---------------------------------------------------------------- state and rubric
def test_nodes_cannot_write_other_agents_keys():
    async def rogue(state):
        return {"analysis": None, "research": None}

    with pytest.raises(StateOwnershipError, match="research"):
        asyncio.run(guarded("analyst", rogue)(initial_state(TASK)))


def test_rubric_detects_missing_products_and_inconsistency():
    state = initial_state(TASK)
    rubric, problems = evaluate_rubric(state)
    assert not any(v for k, v in rubric.items() if k != "knowledge_complete") and "no hay investigación" in problems[0]
    assert rubric["knowledge_complete"]          # a market-only question does not need documentation (N/A)
    reviews = [Review(**r) for r in sources.PRODUCTS["SoundMax Pro"]["reviews"]]
    state["research"] = ResearchFindings(products=[ProductFindings(product="SoundMax Pro", found=True, reviews=reviews)],
                                         summary="")
    rubric, problems = evaluate_rubric(state)
    assert not rubric["research_complete"]
    assert any("AudioZen X" in p for p in problems) and any("precios de SoundMax Pro" in p for p in problems)


# ---------------------------------------------------------------- tools
def test_search_tool_resolves_aliases_and_suggests():
    found = asyncio.run(search_reviews.ainvoke({"product": "soundmax"}))
    assert found["product"] == "SoundMax Pro" and found["review_count"] == 6
    missing = asyncio.run(search_reviews.ainvoke({"product": "AudioZen Ultra"}))
    assert missing["found"] is False and missing["suggestions"] == ["AudioZen X"]


def test_merge_keeps_previous_rounds():
    first = merge_findings(None, [("search_reviews", {"product": "SoundMax Pro"},
                                   asyncio.run(search_reviews.ainvoke({"product": "SoundMax Pro"})))], "r1")
    second = merge_findings(first, [("search_reviews", {"product": "AudioZen X"},
                                     asyncio.run(search_reviews.ainvoke({"product": "AudioZen X"})))], "r2")
    assert {p.product for p in second.products} == {"SoundMax Pro", "AudioZen X"} and second.summary == "r2"


def test_sentiment_handles_negation_and_modifiers():
    assert review_polarity("Excelente sonido, muy cómodos") == 1
    assert review_polarity("Se rompió al mes. Mala calidad.") == -1
    assert review_polarity("No están mal") > 0                               # negation flips "mal"
    assert review_polarity("Buen sonido, aunque un poco caros") == 0          # "un poco" is a modifier


def test_analyst_tools_only_see_the_researched_products():
    reviews = [Review(**r) for r in sources.PRODUCTS["AudioZen X"]["reviews"]]
    tools = {t.name: t for t in make_analyst_tools(
        ResearchFindings(products=[ProductFindings(product="AudioZen X", found=True, reviews=reviews)], summary=""))}
    stats = tools["compute_statistics"].invoke({"product": "AudioZen X"})
    assert stats["avg_rating"] == 2.83 and stats["review_count"] == 6
    assert "error" in tools["analyze_sentiment"].invoke({"product": "SoundMax Pro"})   # not researched


# ---------------------------------------------------------------- rate limits
def test_rate_limit_waits_and_retries_the_same_model(monkeypatch):
    import app.orchestrator.agents.llm as llm
    monkeypatch.setattr(llm, "RATE_LIMIT_WAIT_SECONDS", 0.01)
    attempts = []

    async def call(model):
        attempts.append(model)
        if len(attempts) == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota")
        return "ok"

    class Model:
        model = "gemini-flash-lite-latest"

    same = Model()
    assert asyncio.run(llm.with_fallback([same, same], call, "test")) == "ok"
    assert len(attempts) == 2                                   # waited and retried once, no duplicate fallback


def test_duplicate_fallback_is_not_retried_on_other_errors():
    import app.orchestrator.agents.llm as llm
    attempts = []

    async def call(model):
        attempts.append(model)
        raise ConnectionError("down")

    class Model:
        model = "same-model"

    with pytest.raises(ConnectionError):
        asyncio.run(llm.with_fallback([Model(), Model()], call, "test"))
    assert len(attempts) == 1


def test_a_failing_source_does_not_stop_the_research_agent(monkeypatch):
    # Module 7 (f2): the reviews source raised and the whole researcher died, so prices were never fetched
    async def down(product):
        raise ConnectionError("fuente caída")

    monkeypatch.setattr(sources, "fetch_reviews", down)
    result = asyncio.run(search_reviews.ainvoke({"product": "SoundMax Pro"}))
    assert result["found"] is False and result["source_unavailable"] and "no está disponible" in result["error"]
    supervisor = ScriptedSupervisor(("researcher", "Buscá"), ("synthesizer", "Respondé"), ("FINISH", ""))
    worker = [calls(("search_reviews", "SoundMax Pro"), ("search_prices", "SoundMax Pro")), text("Sin reseñas."),
              calls(("search_reviews", "SoundMax Pro")), text("Siguen sin reseñas."), *SYNTHESIS]
    state = run(supervisor, worker, task="¿Cuánto cuestan los SoundMax Pro?")
    soundmax = state["research"].get("SoundMax Pro")
    assert soundmax.prices and not soundmax.reviews          # prices were fetched even with the reviews down
    assert not any(c.error for c in state["contributions"] if c.agent == "researcher")   # the agent did not crash


def test_daily_quota_skips_the_wait_and_the_model(monkeypatch):
    # Pre-entrega 7: a 429 for the DAILY quota was retried after 30 s, again and again, for 8 hours
    import app.orchestrator.agents.llm as llm
    monkeypatch.setattr(llm, "RATE_LIMIT_WAIT_SECONDS", 30)          # it must NOT wait these 30 s
    monkeypatch.setattr(llm, "_exhausted_until", {})
    daily = RuntimeError("429 RESOURCE_EXHAUSTED. 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
                         "'retryDelay': '31523s'")
    calls = []

    class Model:
        def __init__(self, model):
            self.model = model

    primary, fallback = Model("gemini-3.8-flash"), Model("gemini-flash-lite-latest")

    async def call(model):
        calls.append(model.model)
        if model is primary:
            raise daily
        return "ok"

    started = time.perf_counter()
    assert asyncio.run(llm.with_fallback([primary, fallback], call, "test")) == "ok"
    assert asyncio.run(llm.with_fallback([primary, fallback], call, "test")) == "ok"
    assert time.perf_counter() - started < 1                        # no 30 s waits
    assert calls == ["gemini-3.8-flash", "gemini-flash-lite-latest", "gemini-flash-lite-latest"]   # skipped 2nd time
    assert 31000 < llm._exhausted_until["gemini-3.8-flash"] - time.monotonic() <= 31523
    assert llm.daily_quota_cooldown(RuntimeError("429 RESOURCE_EXHAUSTED per minute")) is None   # per-minute: waits


# ------------------------------------------------------------------ products outside the catalog
def test_unknown_products_are_detected():
    from app.orchestrator.intent import unknown_products

    assert unknown_products("¿Qué garantía tienen los auriculares SonicWave 9000?") == ["SonicWave 9000"]
    assert unknown_products("¿Los XB-500 tienen LDAC?") == ["XB-500"]
    assert unknown_products("Compará SoundMax Pro y AudioZen X en TecnoShop y AudioWorld") == []
    assert unknown_products("Los BassBoom 3 tienen IP67, PartyLink y USB-C de 30 W") == []
    assert unknown_products("¿Qué arregla el firmware 2.1.4?") == []


async def test_out_of_catalog_goes_straight_to_the_synthesizer(monkeypatch):
    monkeypatch.setenv("FAKE_LLM_LATENCY_SECONDS", "0")
    monkeypatch.setenv("LLM_PROVIDER", "fake")   # no rate limiter (with gemini it defaults to 12 requests/minute)
    graph = build_graph(fake_models("supervisor"), fake_models("worker"))
    final = await graph.ainvoke(initial_state("¿Qué garantía tienen los auriculares SonicWave 9000?"),
                                {"recursion_limit": 30})
    assert [d.next_agent for d in final["decisions"]] == ["synthesizer", "FINISH"]
    assert "SonicWave 9000" in final["final_answer"] and final.get("knowledge") is None
