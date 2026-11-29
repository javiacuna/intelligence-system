"""The traced test scenarios of the final delivery: each one runs END TO END through the API (queue, worker,
checkpointer, agents, RAG) and is checked twice: against the API result and against its trace in Phoenix.

    1. rag          a documentation question → only the knowledge agent (RETRIEVER spans, cited sources)
    2. market       reviews and prices → researcher + analyst, no RAG
    3. mixed        market + documentation in the same question → every specialist
    4. follow-up    a conversation of two turns: the second question has no product, it comes from the first
                    (same thread in the checkpointer, same session in Phoenix)
    5. hitl         a critical task (3 products) → WAITING_APPROVAL → approved → DONE
    6. delivery     send the answer by email → approval of the delivery → the report is in /outbox
    7. unknown      a product that is not in the documentation → the answer says so, nothing is made up

They run one after the other (the Gemini free tier allows few requests per minute). Results in
results/scenarios.md and results/scenarios.json.

    python scripts/run_scenarios.py                  all of them
    python scripts/run_scenarios.py --only rag hitl  some of them
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import find_dotenv, load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phoenix_api import Phoenix  # noqa: E402

load_dotenv(find_dotenv(usecwd=True))

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FINAL = {"DONE", "REJECTED", "FAILED"}
REVIEWER = {"approved": True, "reviewer": "run_scenarios", "comment": "aprobado por el script de escenarios"}


# ------------------------------------------------------------------ checks over the API result
def flow(job) -> list[str]:
    return (job.get("result") or {}).get("flow", [])


def sources(job) -> list[str]:
    return (job.get("result") or {}).get("sources", [])


def answer(job) -> str:
    return (job.get("result") or {}).get("final_answer") or ""


Check = tuple[str, Callable[[list[dict]], bool]]

SCENARIOS: dict[str, dict[str, Any]] = {
    "rag": {
        "title": "Pregunta de documentación (solo RAG)",
        "turns": [{"task": "¿Cuánto dura la batería de los SoundMax Pro con la cancelación de ruido activada "
                           "y qué resistencia al agua tienen?"}],
        "checks": [("terminó DONE", lambda j: j[-1]["status"] == "DONE"),
                   ("usó el agente de conocimiento", lambda j: "knowledge" in flow(j[-1])),
                   ("no pidió reseñas ni precios", lambda j: "researcher" not in flow(j[-1])),
                   ("cita fuentes de la ficha", lambda j: any("SoundMax Pro" in s for s in sources(j[-1])))],
        "kinds": ["RETRIEVER", "EMBEDDING", "LLM", "TOOL"],
    },
    "market": {
        "title": "Reseñas y precios (sin RAG)",
        "turns": [{"task": "¿Qué opinan los clientes de los AudioZen X y en qué tienda están más baratos?"}],
        "checks": [("terminó DONE", lambda j: j[-1]["status"] == "DONE"),
                   ("investigador y analista", lambda j: {"researcher", "analyst"} <= set(flow(j[-1]))),
                   ("no consultó la documentación", lambda j: "knowledge" not in flow(j[-1]))],
        "kinds": ["LLM", "TOOL"],
    },
    "mixed": {
        "title": "Mercado + documentación en la misma pregunta",
        "turns": [{"task": "Para el gimnasio, ¿me conviene más SoundMax Pro o AudioZen X? Tené en cuenta qué dicen "
                           "las reseñas, el precio y la resistencia al sudor de cada uno."}],
        "checks": [("terminó DONE", lambda j: j[-1]["status"] == "DONE"),
                   ("todos los especialistas", lambda j: {"researcher", "analyst", "knowledge"} <= set(flow(j[-1]))),
                   ("cita la documentación", lambda j: len(sources(j[-1])) > 0)],
        "kinds": ["RETRIEVER", "LLM", "TOOL"],
    },
    "follow-up": {
        "title": "Conversación de dos turnos (memoria en el checkpointer)",
        "turns": [{"task": "¿Qué garantía tienen los AudioZen X? ¿Cubre las bisagras?"},
                  {"task": "¿Y si los compro en AudioWorld, cuántos días tengo para devolverlos?", "same_conversation": True}],
        "checks": [("los dos turnos DONE", lambda j: all(x["status"] == "DONE" for x in j)),
                   ("misma conversación", lambda j: j[0]["conversation_id"] == j[1]["conversation_id"]),
                   ("el 2.º turno encontró la política de AudioWorld",
                    lambda j: any("Políticas" in s or "AudioWorld" in s for s in sources(j[1])))],
        "kinds": ["RETRIEVER"],
    },
    "hitl": {
        "title": "Tarea crítica con aprobación humana",
        "turns": [{"task": "Armá un ranking de SoundMax Pro, AudioZen X y BassBoom 3 según las reseñas y el precio, "
                           "y decime cuántos meses de garantía tiene cada uno.", "approve": True}],
        "checks": [("pasó por WAITING_APPROVAL", lambda j: any(a["stage"] == "execution" for a in j[-1]["approvals"])),
                   ("aprobada y DONE", lambda j: j[-1]["status"] == "DONE"),
                   ("analizó los 3 productos", lambda j: len((j[-1].get("result") or {}).get("products", [])) == 3)],
        "kinds": ["RETRIEVER", "LLM"],
    },
    "delivery": {
        "title": "Envío por email (aprobación de la entrega)",
        "turns": [{"task": "Resumí la política de devoluciones de TecnoShop, AudioWorld y MegaStore para los SoundMax Pro.",
                   "deliver_to": "cliente@example.com", "approve": True}],
        "checks": [("aprobación de la entrega", lambda j: any(a["stage"] == "delivery" for a in j[-1]["approvals"])),
                   ("entregado", lambda j: (j[-1].get("result") or {}).get("delivered_to") == "cliente@example.com")],
        "kinds": ["RETRIEVER"],
    },
    "unknown": {
        "title": "Producto que no está en la documentación",
        "turns": [{"task": "¿Qué garantía tienen los auriculares SonicWave 9000?"}],
        "checks": [("terminó DONE", lambda j: j[-1]["status"] == "DONE"),
                   ("no consulta a los especialistas", lambda j: flow(j[-1]) == ["synthesizer", "FINISH"]),
                   ("no usa documentación de otro producto", lambda j: sources(j[-1]) == []),
                   ("aclara que no tiene datos", lambda j: "SonicWave" in answer(j[-1]))],
        "kinds": [],
    },
}


# ------------------------------------------------------------------ running
async def run_turn(client: httpx.AsyncClient, turn: dict, conversation_id: str | None, timeout: float) -> dict:
    body = {"task": turn["task"]}
    if turn.get("deliver_to"):
        body["deliver_to"] = turn["deliver_to"]
    if conversation_id:
        body["conversation_id"] = conversation_id
    response = await client.post("/tasks", json=body)
    response.raise_for_status()
    job_id = response.json()["job_id"]
    started = time.monotonic()
    deadline = started + timeout
    last_report = started
    while time.monotonic() < deadline:
        view = (await client.get(f"/tasks/{job_id}")).json()
        if time.monotonic() - last_report >= 15:   # a sign of life: the free tier allows few requests per minute
            last_report = time.monotonic()
            print(f"     … {view['status']} hace {last_report - started:.0f} s (job {job_id[:8]})", flush=True)
        if view["status"] in FINAL:
            return view
        if view["status"] == "WAITING_APPROVAL":
            stage = (view.get("approval_request") or {}).get("stage")
            if not turn.get("approve"):
                return view
            print(f"     ⏸  esperando aprobación ({stage}) → apruebo")
            await client.post(f"/tasks/{job_id}/approve", json=REVIEWER)
        await asyncio.sleep(1)
    return {**view, "status": "TIMEOUT"}


async def run_scenario(client: httpx.AsyncClient, name: str, timeout: float) -> dict:
    spec = SCENARIOS[name]
    print(f"\n▶ {name}: {spec['title']}")
    jobs: list[dict] = []
    started = time.perf_counter()
    for turn in spec["turns"]:
        conversation = jobs[-1]["conversation_id"] if turn.get("same_conversation") and jobs else None
        print(f"   · {turn['task'][:90]}")
        job = await run_turn(client, turn, conversation, timeout)
        print(f"     {job['status']} · {' → '.join(flow(job)) or '—'} · {job.get('run_seconds', 0):.1f} s")
        jobs.append(job)
    checks = []
    for label, check in spec["checks"]:
        try:
            ok = bool(check(jobs))
        except Exception:
            ok = False
        checks.append({"check": label, "ok": ok})
        print(f"     {'✅' if ok else '❌'} {label}")
    return {"name": name, "title": spec["title"], "seconds": round(time.perf_counter() - started, 1),
            "expected_kinds": spec["kinds"], "checks": checks,
            "jobs": [{"job_id": j["job_id"], "conversation_id": j.get("conversation_id"), "task": j["task"],
                      "status": j["status"], "flow": flow(j), "sources": sources(j), "answer": answer(j),
                      "approvals": [a["stage"] for a in j.get("approvals", [])], "error": j.get("error"),
                      "run_seconds": j.get("run_seconds"), "trace_ids": j.get("trace_ids", [])} for j in jobs]}


async def add_phoenix(report: dict, phoenix_url: str, project: str, started: datetime, finished: datetime) -> None:
    await asyncio.sleep(5)   # the exporter sends spans in batches
    async with Phoenix(phoenix_url, project) as phoenix:
        for scenario in report["scenarios"]:
            kinds: dict[str, int] = {}
            for job in scenario["jobs"]:
                job["traces"] = []
                for trace_id in job["trace_ids"]:
                    info = await phoenix.trace(trace_id)
                    job["traces"].append({"trace_id": trace_id, **(info or {"missing": True})})
                    for kind, count in (info or {}).get("kinds", {}).items():
                        kinds[kind.upper()] = kinds.get(kind.upper(), 0) + count
            scenario["span_kinds"] = kinds
            traced = all(t.get("spans") for j in scenario["jobs"] for t in j["traces"]) and any(
                j["traces"] for j in scenario["jobs"])
            scenario["checks"].append({"check": "trazado en Phoenix", "ok": traced})
            for kind in scenario["expected_kinds"]:
                scenario["checks"].append({"check": f"spans {kind} en la traza", "ok": kinds.get(kind, 0) > 0})
            if scenario["name"] == "follow-up":
                sessions = {t.get("session") for j in scenario["jobs"] for t in j["traces"]}
                one_session = len(sessions) == 1 and None not in sessions
                scenario["checks"].append({"check": "una sola sesión en Phoenix", "ok": one_session})
        report["phoenix"] = {"project": project, **await phoenix.latency_quantiles(started, finished)}


def describe_models(models: dict | None) -> str:
    if not models:
        return "—"
    return (f"`{models.get('provider')}` · supervisor `{', '.join(models.get('supervisor', []))}` · "
            f"especialistas `{', '.join(models.get('workers', []))}` · embeddings `{models.get('embeddings')}`")


def markdown(report: dict) -> str:
    passed = sum(c["ok"] for s in report["scenarios"] for c in s["checks"])
    total = sum(len(s["checks"]) for s in report["scenarios"])
    lines = [f"# Escenarios trazados · {report['started_at']}", "",
             f"Modelos: {describe_models(report['models'])} · vector store: `{report['knowledge'].get('store')}` "
             f"({report['knowledge'].get('vectors')} vectores) · verificaciones: **{passed}/{total}**", "",
             "| # | Escenario | Estado | Flujo del supervisor | Fuentes | Spans (Phoenix) | Tokens in/out | Costo | Checks |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, s in enumerate(report["scenarios"], start=1):
        for i, job in enumerate(s["jobs"]):
            traces = job.get("traces", [])
            spans = sum(t.get("spans") or 0 for t in traces)
            prompt = sum(t.get("prompt_tokens") or 0 for t in traces)
            completion = sum(t.get("completion_tokens") or 0 for t in traces)
            cost = sum(t.get("cost_usd") or 0 for t in traces)
            checks = f"{sum(c['ok'] for c in s['checks'])}/{len(s['checks'])}"
            lines.append(
                f"| {n if i == 0 else ''} | {s['title'] if i == 0 else '↳ turno 2'} | {job['status']} | "
                f"{' → '.join(job['flow']) or '—'} | {len(job['sources'])} | {spans or '—'} | "
                f"{prompt or '—'}/{completion or '—'} | {f'US$ {cost:.5f}' if cost else '—'} | "
                f"{checks if i == 0 else ''} |")
    if report.get("phoenix"):
        ph = report["phoenix"]
        fmt = lambda ms: f"{ms / 1000:.1f} s" if ms is not None else "—"  # noqa: E731
        lines += ["", f"Latencia de las trazas en Phoenix (proyecto `{ph['project']}`): p50 {fmt(ph['p50_ms'])} · "
                      f"p95 {fmt(ph['p95_ms'])}"]
    lines += ["", "## Detalle", ""]
    for s in report["scenarios"]:
        lines += [f"### {s['title']}", ""]
        lines += [f"- {'✅' if c['ok'] else '❌'} {c['check']}" for c in s["checks"]]
        if s.get("span_kinds"):
            lines.append("- spans por tipo: " + ", ".join(f"{k} {v}" for k, v in sorted(s["span_kinds"].items())))
        for job in s["jobs"]:
            lines += ["", f"**Pregunta:** {job['task']}", "",
                      f"**Respuesta:** {job['answer'] or job.get('error') or '—'}", ""]
            if job["sources"]:
                lines.append("**Fuentes:** " + "; ".join(job["sources"]))
            lines.append(f"`job {job['job_id']}` · `conversación {job['conversation_id']}` · "
                         f"trazas {', '.join(f'`{t}`' for t in job['trace_ids']) or '—'}")
        lines.append("")
    return "\n".join(lines) + "\n"


async def merge_with_previous(report: dict, args) -> dict:
    """--only replaces those scenarios in results/scenarios.json and keeps the rest; the Phoenix p50/p95 is
    recomputed over the whole period (from the first run to now)."""
    path = RESULTS_DIR / "scenarios.json"
    if not path.exists():
        return report
    previous = json.loads(path.read_text(encoding="utf-8"))
    fresh = {s["name"]: s for s in report["scenarios"]}
    kept = {s["name"]: s for s in previous.get("scenarios", []) if s["name"] not in fresh}
    merged = {**kept, **fresh}
    report["scenarios"] = [merged[name] for name in SCENARIOS if name in merged]
    report["started_at"] = previous.get("started_at", report["started_at"])
    try:
        async with Phoenix(args.phoenix, args.project) as phoenix:
            quantiles = await phoenix.latency_quantiles(datetime.fromisoformat(report["started_at"]), datetime.now(UTC))
            report["phoenix"] = {"project": args.project, **quantiles}
    except Exception as e:
        print(f"No pude recalcular la latencia en Phoenix ({e})")
    print(f"Combinado con el informe anterior: {', '.join(kept) or '—'} se conservan")
    return report


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--phoenix", default=os.getenv("PHOENIX_URL", "http://localhost:6006"))
    parser.add_argument("--project", default=os.getenv("PHOENIX_PROJECT_NAME", "intelligence-system"))
    parser.add_argument("--only", nargs="+", choices=list(SCENARIOS), help="run only these scenarios")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per turn")
    args = parser.parse_args()

    names = args.only or list(SCENARIOS)
    started = datetime.now(UTC)
    async with httpx.AsyncClient(base_url=args.api, timeout=30) as client:
        health = (await client.get("/health")).json()
        print(f"API {health['status']} · modelos {health.get('models')} · conocimiento {health.get('knowledge')}")
        scenarios = [await run_scenario(client, name, args.timeout) for name in names]
    finished = datetime.now(UTC)
    report = {"started_at": started.isoformat(timespec="seconds"), "models": health.get("models"),
              "knowledge": health.get("knowledge") or {}, "scenarios": scenarios}
    try:
        await add_phoenix(report, args.phoenix, args.project, started, finished)
    except Exception as e:
        print(f"\nNo pude leer Phoenix ({e}); el informe queda sin las métricas de las trazas.")

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.only:   # re-running some scenarios: keep the others from the previous report
        report = await merge_with_previous(report, args)
    (RESULTS_DIR / "scenarios.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    text = markdown(report)
    (RESULTS_DIR / "scenarios.md").write_text(text, encoding="utf-8")
    failed = [f"{s['name']}: {c['check']}" for s in report["scenarios"] for c in s["checks"] if not c["ok"]]
    print(f"\n{'Todo OK' if not failed else 'Fallaron: ' + '; '.join(failed)}")
    print("Guardado en results/scenarios.md y results/scenarios.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
