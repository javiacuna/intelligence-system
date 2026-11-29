# Capturas de Phoenix

Sacalas **después de correr los escenarios** con Gemini:

```bash
./run.sh scenarios
```

Abrí <http://localhost:6006> → proyecto **`intelligence-system`**. Arriba a la derecha, poné el rango en **Last 15 Min** o **Last Hour**.

| Archivo | Pantalla | Qué tiene que verse |
|---|---|---|
| `01-trazas.png` | Pestaña **Traces** | Las trazas `job.start` y `job.resume` de los 7 escenarios (son 9 o más), con las columnas **latency**, **total tokens** y **total cost**. Si no aparecen, activalas en **Columns** |
| `02-traza-rag.png` | Click en la traza del escenario 1 (batería de los SoundMax Pro) | El árbol `job.start → LangGraph → run_orchestrator → knowledge → search_knowledge_base → rag.hybrid_search` (RETRIEVER) → `rag.embed_query` (EMBEDDING). Con el span `rag.hybrid_search` seleccionado, en el panel derecho se ven los **documentos recuperados con su puntaje** |
| `03-sesion-conversacion.png` | Pestaña **Sessions** → la sesión del escenario 4 | Las dos preguntas de la misma conversación, una debajo de la otra |
| `04-hitl.png` | **Sessions** → la sesión del escenario 5 | `job.start`, que termina en `WAITING_APPROVAL`, y `job.resume` después de aprobar |
| `05-latencia-y-costo.png` | Pestaña **Metrics** | El gráfico **Trace latency** con el recuadro de p50/p95 (pasá el mouse por el punto) y el gráfico **Cost** |
| `06-swagger.png` | <http://localhost:8000/docs> | Los endpoints agrupados: tasks, conversations, knowledge, human-in-the-loop, ops |

Los números (tokens, costo, latencia p50/p95) también quedan en `results/scenarios.md`. El script los pide a Phoenix por GraphQL, así que tienen que coincidir con las capturas.
