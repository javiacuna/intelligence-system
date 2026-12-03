# Intelligence System: asistente de compra con agentes, RAG y trazas

Entrega final del curso de **AI Engineering** (Coderhouse). Es un sistema multi-agente de grado de producción que junta lo construido en los módulos 6 y 7:

- **RAG** sobre la documentación oficial de los productos: fichas técnicas, garantías, políticas de las tiendas y preguntas frecuentes. La búsqueda es híbrida (embeddings + BM25 fusionados con RRF) y las respuestas citan sus fuentes.
- **Agentes con supervisor** (LangGraph). Un supervisor decide qué especialista trabaja:
  - el investigador, que trae reseñas y precios;
  - el analista, que calcula sentimiento y estadísticas;
  - el documentalista, que usa el RAG;
  - el sintetizador, que redacta la respuesta.
- **API profesional, 100 % async**:
  - FastAPI con una cola en Redis, workers aparte y validación con Pydantic de todas las entradas y salidas;
  - aprobación humana para las tareas críticas;
  - **conversaciones persistentes**: un Checkpointer de LangGraph sobre Redis hace que una conversación sobreviva a un reinicio del servidor.
- **Trazabilidad** con Arize Phoenix: cada pregunta es una traza con sus agentes, llamadas al LLM, herramientas, búsquedas del RAG (spans `RETRIEVER` y `EMBEDDING`), tokens y costo. Cada conversación es una sesión.

El dominio es el mismo del curso: tres productos de audio (**SoundMax Pro**, **AudioZen X** y **BassBoom 3**) vendidos en tres tiendas (**TecnoShop**, **AudioWorld** y **MegaStore**). Algunas preguntas que responde:

> ¿Cuánto dura la batería de los SoundMax Pro con la cancelación de ruido y aguantan la lluvia?
> *(documentación → solo el documentalista, con citas)*
>
> Para el gimnasio, ¿me conviene SoundMax Pro o AudioZen X? Tené en cuenta las reseñas, el precio y la resistencia al sudor.
> *(mercado + documentación → todos los especialistas)*
>
> ¿Y si los compro en AudioWorld, cuántos días tengo para devolverlos?
> *(seguimiento: el producto sale de la conversación)*

---

## Arranque rápido: un solo comando

Necesitás **Docker Desktop** abierto y una API key de Gemini (el plan gratuito alcanza).

```bash
git clone https://github.com/javiacuna/intelligence-system.git
cd intelligence-system
cp .env.example .env          # y completá GOOGLE_API_KEY
./run.sh
```

`run.sh` hace cuatro cosas:

1. Verifica Docker y el `.env`.
2. Corre `docker compose up -d --build`.
3. Espera a que la API responda.
4. Muestra las URLs.

Lo mismo sin el script: `docker compose up --build`.

| Servicio | URL |
|---|---|
| API (Swagger, para probar todos los endpoints) | <http://localhost:8000/docs> |
| Phoenix (trazas, sesiones, costo, latencia) | <http://localhost:6006> |

**Sin API key:** `./run.sh --offline` levanta todo el sistema con un modelo determinístico de reglas y embeddings locales. El flujo, la cola, los checkpoints, el RAG, la aprobación humana y las trazas son los reales. Sirve para revisarlo sin gastar cuota (ver [Modo offline](#modo-offline)).

Otros comandos:

```bash
./run.sh scenarios   # los 7 escenarios trazados → results/scenarios.md
./run.sh test        # la suite de tests (necesita la .venv, ver "Desarrollo local")
./run.sh logs        # logs de la API y el worker
./run.sh down        # apagar (los volúmenes conservan conversaciones, vectores y trazas)
```

### Qué levanta Docker Compose

| Servicio | Imagen | Rol |
|---|---|---|
| `redis` | `redis:8.2` (con AOF; en tu máquina, puerto **6380** para no chocar con otro Redis) | Jobs, cola, **checkpoints de LangGraph** (conversaciones) y manifiesto de la ingesta |
| `chroma` | `chromadb/chroma:1.5.9` | Base vectorial (volumen persistente) |
| `phoenix` | `arizephoenix/phoenix:21.0.0` | Trazas (SQLite en un volumen). Con autenticación desactivada (`PHOENIX_ENABLE_AUTH=false`): desde la versión 21 la imagen la activa por defecto y el exportador recibiría 401. Es un stack local |
| `ingest` | la imagen del proyecto | *One-shot*: indexa `knowledge/` y termina. Es incremental, así que en los arranques siguientes no llama a la API de embeddings |
| `api` | la imagen del proyecto | FastAPI: valida, encola y lee. No corre agentes |
| `worker` | la imagen del proyecto | Toma jobs de la cola y corre el grafo. Escala con `--scale worker=3` |

`api` y `worker` arrancan recién cuando `ingest` terminó bien (`service_completed_successfully`). Si un puerto ya está en uso en tu máquina, `run.sh` lo avisa; los puertos se cambian en `.env` (`API_HOST_PORT`, `PHOENIX_HOST_PORT`, `CHROMA_HOST_PORT`, `REDIS_HOST_PORT`).

---

## Arquitectura

![Arquitectura](docs/arquitectura.png)

Una pregunta recorre este camino:

1. `POST /tasks` valida el cuerpo con Pydantic y guarda el job `PENDING`. Si la pregunta continúa una conversación, toma el **lock de esa conversación**. Después encola el job en Redis y responde **202** en milisegundos.
2. Un worker lo saca de la cola con `BLPOP` y corre el grafo con `thread_id = conversation_id`. El Checkpointer guarda cada paso en Redis.
3. El grafo evalúa el riesgo. Si la tarea es crítica, se pausa con `interrupt()` hasta que una persona apruebe. Si no, corre el supervisor multi-agente.
4. El job termina en `DONE`, `WAITING_APPROVAL`, `REJECTED` o `FAILED`. El cliente consulta el estado con `GET /tasks/{id}`.
5. Todo queda trazado en Phoenix: un span raíz `job.start` o `job.resume` con `session_id = conversation_id`.

## El grafo de agentes

![Grafo de agentes](docs/grafo.png)

El grafo exterior (`app/graph.py`) envuelve al orquestador multi-agente (`app/orchestrator/`), que corre como **subgrafo**. Así hereda el Checkpointer y cada paso de cada agente queda guardado. El diagrama generado por LangGraph a partir del grafo compilado está en [`docs/grafo_langgraph.mmd`](docs/grafo_langgraph.mmd) (`python scripts/draw_graph.py`) y coincide con este.

| Nodo | Qué hace | Herramientas | Qué deja en el estado |
|---|---|---|---|
| `assess_risk` | Política de riesgo **en código**: estima el costo según los productos. En un seguimiento sin producto, usa los de la conversación | — | `risk` |
| `approve_execution` / `approve_delivery` | `interrupt()`: el estado queda en Redis hasta `POST /tasks/{id}/approve` | — | `approvals` (auditoría) |
| `supervisor` | Elige el próximo agente con un LLM (salida estructurada `RouteDecision`). Una **rúbrica y unas guardas en código** corrigen las decisiones que rompen una regla | — | `decisions` |
| `researcher` | Reseñas y precios de cada producto | `search_reviews`, `search_prices` | `research` |
| `analyst` | Sentimiento, puntaje y precio promedio | `analyze_sentiment`, `compute_stats` | `analysis` |
| `knowledge` | **RAG**: una búsqueda por tema y producto, con filtros | `search_knowledge_base` | `knowledge` (fragmentos con su referencia) |
| `synthesizer` | Respuesta final. Solo usa los resultados validados, cita la documentación como `[n]` y cierra con una línea `Fuentes:` | — | `final_answer` |
| `send_report` | El efecto externo (email simulado). Solo se llega después de una aprobación humana | — | `delivered_to` |

**Por qué un supervisor con rúbrica.** El LLM elige la ruta, pero no es la única garantía:

- `app/orchestrator/intent.py` clasifica en código qué necesita el pedido:
  - *mercado* (reseñas, precios);
  - *documentación* (fichas, garantías, políticas, soporte);
  - las dos.
- La rúbrica marca qué falta.
- Las guardas impiden:
  - terminar sin respuesta;
  - pedir reseñas cuando la pregunta es solo de documentación (sería gastar tokens);
  - sintetizar sin la documentación que hace falta;
  - pasar el límite de rondas por agente.

Cada corrección queda registrada como `[regla del sistema]` en la decisión. Ese registro se ve en la traza.

**Productos fuera del catálogo.** Si preguntan por un producto que no existe ("¿qué garantía tienen los SonicWave 9000?"), el sistema lo detecta en código y va directo al sintetizador. El sintetizador aclara que no hay datos y nombra el catálogo. Se evitan así dos problemas: buscar en la documentación y terminar respondiendo con la garantía de *otro* producto (una alucinación por recuperación), y gastar llamadas.

---

## RAG: documentación con búsqueda híbrida

La base de conocimiento son 8 documentos Markdown en [`knowledge/`](knowledge), con *front matter* (`title`, `product`, `doc_type`):

| Tipo (`doc_type`) | Documentos |
|---|---|
| `ficha_tecnica` | Una por producto: batería, conectividad, resistencia al agua, peso, qué trae la caja |
| `garantia` | Una por producto: plazo, qué cubre y qué no, cómo reclamar |
| `politica_tienda` | Plazos de devolución y cambio, cargos y cuotas de las tres tiendas (`product: todos`) |
| `faq` | Soporte técnico: emparejar, resetear, firmware, cuidados (cada sección se asigna a su producto) |

### Ingesta (`app/rag/documents.py`, `app/rag/ingest.py`)

1. **Chunking por estructura.** Primero se corta por sección (`##`). Una sección larga se divide con `RecursiveCharacterTextSplitter`: 1.200 caracteres con 150 de solapamiento, cortando por párrafo, renglón, oración y palabra, en ese orden. El corte respeta los temas y no mezcla la garantía con la batería.
2. **Encabezado contextual.** Cada chunk empieza con `Título - Sección`. Un fragmento como "12 meses desde la compra" suelto no dice de qué producto es. Con el encabezado sí, para los embeddings y para BM25.
3. **Metadatos** para filtrar: `product`, `doc_type`, `title`, `section`. Las políticas y la FAQ general (`product: todos`) aparecen en el filtro de cualquier producto.
4. **Incremental.** Un manifiesto en Redis guarda `chunk_id → hash` (`rag:manifest:<store>:<colección>`), y el hash incluye el modelo de embeddings:
   - Solo se embeben los chunks nuevos o cambiados.
   - Los que ya no existen se borran.
   - Si el volumen de la base se perdió, se reindexa todo.

   La segunda ingesta cuesta 0 llamadas.
5. **Reintentos** ante 429/503 de la API de embeddings (plan gratuito), en lotes de 32.

```bash
python scripts/ingest.py                                  # incremental
python scripts/ingest.py --rebuild                        # todo de nuevo (p. ej. al cambiar EMBEDDING_MODEL)
python scripts/ingest.py --search "garantía de las bisagras" --product "AudioZen X"
```

### Recuperación híbrida (`app/rag/retriever.py`)

```
consulta ─┬─► embedding (Gemini, async) ─► Chroma/Pinecone (top 10, filtro) ─┐
          │                                                                   ├─► RRF ─► top k con referencia
          └─► BM25 sobre los chunks (top 10, mismo filtro) ──────────────────┘
```

- Los **embeddings** encuentran paráfrasis ("cuánto aguanta" ≈ "autonomía").
- **BM25** encuentra términos exactos que los embeddings difuminan: `IPX4`, `LDAC`, `PartyLink`, `firmware 2.1.4`. Usa tokenización en español: sin tildes, sin *stopwords* y con plurales unificados ("bisagras" = "bisagra").
- **Reciprocal Rank Fusion** (`Σ peso / (60 + posición)`) combina posiciones, no puntajes, así que no hace falta normalizar escalas distintas. El peso de cada ranking se configura con `RAG_VECTOR_WEIGHT`.
- **Degradación:** si la base vectorial o la API de embeddings fallan, la búsqueda sigue solo con BM25 y lo registra en la traza.
- Cada resultado dice en qué posición lo encontró cada ranking (`vector_rank`, `bm25_rank`), para depurar la recuperación.

### Chroma o Pinecone, por variable de entorno

`VECTOR_STORE=chroma` es el valor por defecto (local, en Docker). Con `VECTOR_STORE=pinecone` se usa Pinecone serverless:

- el índice se crea si no existe y se verifica su dimensión;
- `RAG_COLLECTION` es el *namespace*;
- se configura con `PINECONE_API_KEY`, `PINECONE_INDEX`, `PINECONE_CLOUD` y `PINECONE_REGION`.

Las dos implementaciones (`app/rag/stores.py`) cumplen el mismo protocolo `VectorStore` y usan clientes **async**: `chromadb.AsyncHttpClient` y `AsyncPinecone`. El resto del sistema no sabe cuál está activa. Para los tests también hay una `MemoryStore`.

### La herramienta del agente, validada con Pydantic

`search_knowledge_base` tiene `args_schema=KnowledgeQuery`. Los argumentos que genera el LLM se validan **antes** de tocar la base:

| Campo | Regla |
|---|---|
| `query` | Entre 3 y 500 caracteres |
| `doc_type` | Uno de los 4 tipos (`Literal`) |
| `top_k` | Entre 1 y 8 |
| Campos extra | Prohibidos (`extra="forbid"`) |

La salida es un `KnowledgeResult`. Si la base está caída, la herramienta devuelve el error **como dato**: el agente lo ve y el grafo sigue. Lo que el sintetizador cita sale de los resultados de la herramienta, nunca del texto del LLM.

---

## Conversaciones que sobreviven a un reinicio

- **Una conversación es un thread** del Checkpointer (`thread_id = conversation_id`). Cada pregunta es una nueva ejecución sobre el mismo estado.
- El estado guarda los `turns` de la conversación: pregunta, respuesta, `job_id` y hora. Es una lista con reductor `operator.add`.
- Antes de correr el orquestador, el grafo arma el contexto con los últimos `CONVERSATION_CONTEXT_TURNS` turnos (3 por defecto). Así se resuelven referencias como "¿y la garantía?" o "si los compro en AudioWorld...".
- Los campos de cada turno (riesgo, respuesta, fuentes, resultado) se reinician al empezar la pregunta siguiente. El historial y las aprobaciones se acumulan.
- **El Checkpointer está en Redis** (`app/checkpointer.py`, `AsyncRedisCheckpointer`). Si se apaga la API y el worker y se vuelven a levantar, la conversación sigue: lo verifican `test_conversation_survives_a_restart` y `test_approval_works_after_a_restart`.
- Con `CHECKPOINTER=langgraph-redis` se usa el `AsyncRedisSaver` oficial, que necesita Redis 8 o Redis Stack (el de Docker Compose lo es).
- **Un job a la vez por conversación.** Dos ejecuciones simultáneas sobre el mismo thread pisarían sus checkpoints:
  - El lock es un `SET NX` que se toma al crear el job y se libera, con un compare-and-delete en Lua, cuando el job llega a un estado final.
  - Una segunda pregunta mientras corre la primera recibe **409**.
  - Un job esperando aprobación mantiene el lock.

```bash
# 1.ª pregunta: crea la conversación
curl -s localhost:8000/tasks -H 'content-type: application/json' \
  -d '{"task": "¿Qué garantía tienen los AudioZen X? ¿Cubre las bisagras?"}'
# → {"job_id": "…", "conversation_id": "c-123…", "status": "PENDING", "status_url": "/tasks/…"}

# 2.ª pregunta, en la misma conversación (sin nombrar el producto)
curl -s localhost:8000/tasks -H 'content-type: application/json' \
  -d '{"task": "¿Y si los compro en AudioWorld, cuántos días tengo para devolverlos?", "conversation_id": "c-123…"}'

# El historial, leído del checkpoint
curl -s localhost:8000/conversations/c-123…
```

## API

| Método y ruta | Qué hace | Respuestas |
|---|---|---|
| `POST /tasks` | Encola una pregunta (`task`, `conversation_id` y `deliver_to` opcionales) | **202** `TaskCreated` · 409 si la conversación está ocupada · 422 si no valida |
| `GET /tasks/{job_id}` | Estado y resultado: respuesta, flujo del supervisor, productos, **fuentes**, aprobaciones, `trace_ids` | 200 `JobView` · 404 |
| `GET /tasks` | Últimos jobs | 200 |
| `POST /tasks/{job_id}/approve` | Decisión humana (`approved`, `reviewer`, `comment`) | 202 · 409 si el job no está esperando |
| `GET /conversations/{id}` | Turnos y aprobaciones de una conversación, desde el checkpoint | 200 `ConversationView` · 404 |
| `GET /knowledge/search?q=&product=&doc_type=&top_k=` | La búsqueda híbrida, sin pasar por los agentes | 200 `KnowledgeResult` · 422 · 503 |
| `GET /knowledge/status` | Base vectorial, colección, chunks y vectores | 200 · 503 |
| `POST /knowledge/ingest?rebuild=` | Ingesta incremental desde la API | 200 `IngestReport` |
| `GET /outbox` | Los "emails" enviados (solo después de aprobar) | 200 |
| `GET /health` | Redis, base de conocimiento, cola, workers, modelos configurados | 200 (`ok` o `degraded`) · 503 |

Todos los cuerpos de entrada y salida son modelos Pydantic (`app/schemas.py`, `app/rag/models.py`). Por eso el esquema completo está en <http://localhost:8000/docs>. Ninguna ruta corre agentes ni bloquea el event loop: solo leen y escriben Redis con el cliente async.

### Aprobación humana

Una tarea es **crítica** cuando su costo estimado llega al umbral `HITL_COST_THRESHOLD_USD` (con la calibración actual, 3 productos o más). En ese caso el job queda en `WAITING_APPROVAL` hasta que alguien apruebe o rechace.

Si la pregunta pide enviar el resultado por email (`deliver_to`), **siempre** se pide aprobación del borrador antes de enviarlo: es un efecto externo que no se puede deshacer. Cada decisión queda en `approvals`, con revisor, comentario, hora y `job_id`.

---

## Observabilidad en Phoenix

| Qué | Cómo se ve en Phoenix |
|---|---|
| Cada pregunta | Una traza `job.start` (y `job.resume` si pasó por una aprobación) |
| Cada conversación | Una **sesión** (`session_id = conversation_id`) que agrupa sus preguntas |
| Nodos, agentes, LLM (modelo, tokens), herramientas | `LangChainInstrumentor` de OpenInference |
| Búsquedas del RAG | Span `rag.hybrid_search` de tipo **RETRIEVER**, colgado de la herramienta que lo llamó, con la consulta, el filtro y los documentos con su puntaje. El embedding de la consulta es un span hijo de tipo **EMBEDDING** |
| Fuentes de reseñas y precios | Spans **RETRIEVER** `db.*.search` |
| Costo | Phoenix lo calcula con su tabla de precios de `gemini-3.8-flash` y `gemini-flash-lite-latest` |
| Metadatos en todos los spans | `job_id`, `conversation_id`, acción, tags y `prompt_template_version` |

Las peticiones HTTP no se trazan a propósito: cada consulta de *polling* sería una traza de pocos milisegundos y deformaría el p50/p95 del proyecto, que tiene que medir ejecuciones de agentes.

### Los escenarios trazados

`./run.sh scenarios` (o `python scripts/run_scenarios.py`) corre **7 escenarios de punta a punta a través de la API** y verifica cada uno dos veces: contra el resultado del job y contra **su traza en Phoenix** (leída por GraphQL). El informe queda en `results/scenarios.md`.

| # | Escenario | Qué verifica |
|---|---|---|
| 1 | Pregunta de documentación | Solo el documentalista; cita la ficha; spans `RETRIEVER`, `EMBEDDING`, `LLM` y `TOOL` en la traza |
| 2 | Reseñas y precios | Investigador + analista; no consulta la documentación |
| 3 | Mercado + documentación | Todos los especialistas; cita fuentes |
| 4 | Conversación de dos turnos | Misma conversación; el 2.º turno encuentra la política de AudioWorld sin nombrar el producto; **una sola sesión** en Phoenix |
| 5 | Tarea crítica | `WAITING_APPROVAL` → aprobada → `DONE` con los 3 productos |
| 6 | Envío por email | Aprobación de la entrega; el informe llega al outbox |
| 7 | Producto inexistente | Va directo al sintetizador; no usa documentación de otro producto; aclara que no hay datos |

Además, `scripts/load_test.py` manda 5 preguntas concurrentes y pide a Phoenix el costo y el p50/p95. `scripts/token_breakdown.py` reparte tokens y costo por agente.

### Resultados con Gemini

Corrida del 29/11/2026 con Gemini (plan gratuito): supervisor configurado con `gemini-3.8-flash`, especialistas con `gemini-flash-lite-latest`, embeddings `gemini-embedding-001` en Chroma. En esta corrida la cuota gratuita de `gemini-3.8-flash` estaba agotada: el supervisor recibió 429 y **el fallback lo resolvió con `gemini-flash-lite-latest`**, que es el único modelo que aparece en *Top models* de Phoenix (captura 5). **43/43 verificaciones** OK, contra la API y contra Phoenix. El informe completo, con preguntas, respuestas, fuentes y trace ids, está en [`results/scenarios.md`](results/scenarios.md).

| # | Escenario | Flujo del supervisor | Fuentes citadas | Spans | Tokens in / out | Costo |
|---|---|---|---|---|---|---|
| 1 | Documentación (solo RAG) | knowledge → synthesizer | 3 | 48 | 4.772 / 591 | US$ 0,0029 |
| 2 | Reseñas y precios | researcher → analyst → synthesizer | 0 | 71 | 6.476 / 1.041 | US$ 0,0046 |
| 3 | Mercado + documentación | researcher → analyst → knowledge → synthesizer | 10 | 146 | 20.813 / 2.083 | US$ 0,0115 |
| 4 | Conversación, turno 1 | knowledge → synthesizer | 4 | 42 | 4.898 / 708 | US$ 0,0032 |
| 4 | Conversación, turno 2 (sin nombrar el producto) | knowledge → synthesizer | 4 | 42 | 5.613 / 524 | US$ 0,0030 |
| 5 | Tarea crítica (HITL) | researcher → analyst → knowledge → synthesizer | 10 | 135 | 17.841 / 2.452 | US$ 0,0115 |
| 6 | Envío por email (HITL) | knowledge → synthesizer | 4 | 48 | 5.133 / 793 | US$ 0,0035 |
| 7 | Producto inexistente | synthesizer | 0 | 19 | 1.938 / 227 | US$ 0,0012 |
| | **Total (8 preguntas)** | | | **551** | **67.484 / 8.419** | **US$ 0,041** |

**Qué muestran los números:**

- **El ruteo ahorra.** Una pregunta solo de documentación cuesta unos US$ 0,003, y una que además necesita reseñas y precios, unos US$ 0,011: casi 4 veces más. Si el supervisor mandara todo a todos los especialistas, cada pregunta pagaría el precio caro. El producto inexistente sale US$ 0,001 porque la guarda lo manda directo al sintetizador.
- **La memoria de la conversación funciona y es barata.** El 2.º turno ("¿y si los compro en AudioWorld...?") no nombra el producto, y aun así el documentalista buscó la política de devoluciones correcta. Los 3 turnos previos de contexto solo suman unos 700 tokens de entrada.
- **Los escenarios con investigador y analista (3 y 5) son los que más tokens de entrada consumen** (~18-20 mil). Con `python scripts/token_breakdown.py` se ve el reparto por agente; una mejora posible es resumir las reseñas antes de pasárselas al analista y al sintetizador.
- **Errores en las trazas:** Phoenix marca en rojo toda traza con *algún* span con error. Además del timeout, son llamadas a Gemini que devolvieron 429/503 y se resolvieron con el reintento o el modelo de respaldo: los 7 escenarios terminaron bien.
- **Latencia:** el p50 de las trazas es de **30 s**. El p95 (500 s) está inflado por esta corrida: la notebook se suspendió en medio de dos escenarios y el plan gratuito agrega esperas por el límite de llamadas por minuto (12/min). Sin suspensiones, las preguntas de documentación tardan ~30 s y las de mercado, entre 60 y 100 s.

### Capturas de Phoenix

| | |
|---|---|
| ![Trazas](screenshots/01-trazas.png) | ![Traza del RAG](screenshots/02-traza-rag.png) |
| Las trazas de los escenarios, con latencia, tokens y costo. La traza en rojo es el timeout del escenario 2 durante la suspensión de la notebook; la corrida repetida terminó OK | Una pregunta de documentación: `knowledge → search_knowledge_base → rag.hybrid_search` (RETRIEVER) con los documentos y su puntaje |
| ![Sesión de una conversación](screenshots/03-sesion-conversacion.png) | ![HITL](screenshots/04-hitl.png) |
| Las dos preguntas de una conversación en la misma sesión | Tarea crítica: `job.start` hasta la aprobación y `job.resume` después |
| ![Latencia y costo](screenshots/05-latencia-y-costo.png) | ![Swagger](screenshots/06-swagger.png) |
| Métricas del proyecto: latencia p50/p95 y costo | Los endpoints de la API |

---

## Cómo cumple la consigna

| Criterio (peso) | Dónde está |
|---|---|
| **Arquitectura y coherencia (30 %)** | Integración de los módulos 6 y 7: supervisor multi-agente como subgrafo del grafo de la tarea (`app/graph.py`), RAG como un agente más con su herramienta tipada, API + cola + workers. Separación clara: `app/rag` (conocimiento), `app/orchestrator` (agentes), `app/` (API, jobs, HITL, observabilidad). Diagramas: [arquitectura](docs/arquitectura.png) y [grafo](docs/grafo.png) |
| **Async + Pydantic (25 %)** | Endpoints `async`; Redis, Chroma (`AsyncHttpClient`), Pinecone (`AsyncPinecone`), Gemini (`ainvoke`, `aembed_*`) y el grafo (`ainvoke`) asíncronos; la lectura de archivos va en `asyncio.to_thread`; no hay `requests` ni `time.sleep`. La regla `ASYNC` de ruff lo controla. Pydantic en la API (`TaskRequest` con patrones, `TaskCreated`, `JobView`, `ConversationView`, `ApprovalDecision`), en las herramientas (`KnowledgeQuery` con `extra="forbid"`, `KnowledgeResult`) y en las decisiones del supervisor (`RouteDecision`) |
| **Checkpointers + observabilidad (20 %)** | `AsyncRedisCheckpointer` (u `AsyncRedisSaver` oficial) con `thread_id = conversation_id`: las conversaciones y las aprobaciones pendientes sobreviven a reinicios (tests incluidos). Phoenix: trazas, sesiones por conversación, spans `RETRIEVER`/`EMBEDDING` del RAG, costo; 7 escenarios verificados contra sus trazas |
| **Documentación + despliegue (15 %)** | Este README con los diagramas; `docker compose up --build` o `./run.sh` levanta los 6 servicios; `--offline` para revisar sin claves |
| **Entorno, estándares, Python 3.12 (10 %)** | `python:3.12-slim`; `pyproject.toml` (`requires-python >= 3.12`, ruff); `requirements.txt` con versiones fijas y probadas en un entorno limpio con 3.12; toda la configuración por variables de entorno (`.env.example`), incluidos los modelos, el índice de Pinecone y la colección; `.env` fuera de git; contenedores sin root |

---

## Estructura

```
intelligence-system/
├── app/
│   ├── main.py              FastAPI: endpoints y lifespan (Redis → checkpointer → RAG → grafo → workers)
│   ├── graph.py             Grafo de la tarea: riesgo → HITL → orquestador → entrega; conversaciones (turns)
│   ├── hitl.py              Política de riesgo, nodos de aprobación y POST /approve
│   ├── jobs.py              Jobs en Redis: cola, transiciones compare-and-set, lock por conversación
│   ├── worker.py            Saca jobs de la cola y corre/reanuda el grafo (en la API o como proceso aparte)
│   ├── checkpointer.py      AsyncRedisCheckpointer (y el oficial con CHECKPOINTER=langgraph-redis)
│   ├── observability.py     Phoenix: tracer, span raíz por job, sesión por conversación
│   ├── schemas.py           Contratos Pydantic de la API
│   ├── config.py            Settings desde variables de entorno
│   ├── orchestrator/        Sistema multi-agente (módulo 6 + documentalista)
│   │   ├── graph.py         Supervisor ⇄ researcher / analyst / knowledge / synthesizer
│   │   ├── supervisor.py    Prompt, rúbrica en código y guardas
│   │   ├── intent.py        Qué necesita un pedido; productos fuera del catálogo
│   │   ├── state.py         Estado tipado y artefactos de cada agente
│   │   ├── agents/          Un archivo por agente + LLMs (rate limiter, fallback, cortacircuito de cuota)
│   │   └── data/sources.py  Reseñas y precios de ejemplo (las "bases" del investigador)
│   └── rag/
│       ├── documents.py     Front matter, secciones, chunking, encabezado contextual
│       ├── ingest.py        Ingesta incremental con manifiesto en Redis
│       ├── retriever.py     Búsqueda híbrida (vectores + BM25 + RRF) y spans de Phoenix
│       ├── stores.py        Chroma / Pinecone / memoria, con el mismo protocolo async
│       ├── embeddings.py    Gemini o embeddings locales (offline)
│       ├── models.py        KnowledgeQuery, KnowledgeResult, Chunk, IngestReport
│       └── service.py       Apertura en el arranque (con ingesta automática opcional)
├── knowledge/               Los 8 documentos de la base de conocimiento
├── scripts/                 ingest, run_scenarios, load_test, token_breakdown, draw_graph
├── tests/                   73 tests (sin servicios externos)
├── docs/                    Diagramas (Mermaid + PNG)
├── config/offline.env       Configuración del modo sin claves
├── docker-compose.yml · Dockerfile · run.sh
└── pyproject.toml · requirements.txt · requirements-dev.txt · .env.example
```

## Configuración

Todo se configura en `.env` (plantilla comentada en [`.env.example`](.env.example)). No hay valores fijos en el código: cada variable tiene un valor por defecto razonable.

| Variable | Por defecto | Para qué |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `anthropic` o `fake` |
| `GEMINI_MODEL` / `GEMINI_WORKER_MODEL` / `GEMINI_FALLBACK_MODEL` | `gemini-3.8-flash` / `gemini-flash-lite-latest` / — | Modelo del supervisor, de los especialistas y el de respaldo |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `gemini` / `gemini-embedding-001` / `768` | Embeddings |
| `VECTOR_STORE` | `chroma` | `chroma`, `pinecone` o `memory` |
| `RAG_COLLECTION` | `productos` | Colección de Chroma / namespace de Pinecone |
| `PINECONE_API_KEY` / `PINECONE_INDEX` / `PINECONE_CLOUD` / `PINECONE_REGION` | — / `intelligence-system` / `aws` / `us-east-1` | Solo con `VECTOR_STORE=pinecone` |
| `RAG_CANDIDATES` / `RAG_VECTOR_WEIGHT` | `10` / `0.5` | Candidatos por ranking y peso del vectorial en RRF |
| `CONVERSATION_CONTEXT_TURNS` | `3` | Turnos previos que ven los agentes |
| `CHECKPOINTER` | `redis` | `redis` (propio) o `langgraph-redis` (oficial) |
| `HITL_COST_THRESHOLD_USD` | `0.007` | Costo estimado desde el que se pide aprobación |
| `LLM_REQUESTS_PER_MINUTE` | `12` con Gemini | Límite compartido de llamadas (plan gratuito) |
| `PHOENIX_PROJECT_NAME` | `intelligence-system` | Proyecto de Phoenix |

## Desarrollo local (sin Docker para la app)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
docker compose up -d redis chroma phoenix     # solo la infraestructura
python scripts/ingest.py                      # indexa knowledge/ en Chroma (localhost:8001)
uvicorn app.main:app --reload                 # API + worker en el mismo proceso (RUN_WORKER_IN_API=true)
```

## Tests

```bash
python -m pytest -q                                       # 73 tests en ~4 s, sin Redis, Chroma, Phoenix ni API key
CHROMA_TEST_URL=http://localhost:8001 python -m pytest -q # + el test contra un Chroma real
ruff check app scripts tests                              # estilo, imports y llamadas bloqueantes en async
```

| Archivo | Qué prueba |
|---|---|
| `test_api.py` (27) | La API completa sobre `fakeredis` y el modelo offline. Cubre:<br>• el POST que no bloquea y los errores de validación;<br>• el worker, `FAILED` por excepción y por timeout;<br>• aprobar, rechazar y la doble aprobación;<br>• el envío solo después de aprobar;<br>• **el flujo de documentación, el seguimiento que resuelve el producto desde la conversación, la conversación después de un reinicio, el lock por conversación (409)**;<br>• los endpoints de conocimiento, `/health` degradado y 5 jobs en paralelo |
| `test_rag.py` (24) | Front matter, chunking y encabezado contextual, hash que depende del modelo, tokenización en español, términos exactos, filtros, políticas generales, fallback a BM25 si cae la base, validación Pydantic de la herramienta, intención, **ingesta incremental** (agregar, cambiar, borrar) y reindexado de una base vacía |
| `test_orchestrator.py` (19) | Supervisor, rúbrica, guardas, refinamiento, propiedad de las claves del estado, fuentes caídas, cuota agotada y productos fuera del catálogo |
| `test_checkpointer.py` (3) | `interrupt` que sobrevive a un reinicio, subgrafos, historial, TTL |

## Modo offline

`./run.sh --offline` (o `LLM_PROVIDER=fake` + `EMBEDDING_PROVIDER=fake`) reemplaza dos cosas:

- **El LLM**, por un modelo de reglas fijas: el supervisor sigue la rúbrica, los especialistas llaman a sus herramientas y el sintetizador arma la respuesta con los datos y las citas.
- **Los embeddings**, por *feature hashing* local.

Usa otra colección (`productos-offline`) para no mezclar vectores de distinta dimensión. **No es un LLM**: sirve para revisar la arquitectura, la API, el RAG, los checkpoints, el HITL y las trazas sin cuota, y es lo que usan los tests.

## Decisiones de diseño

| Decisión | Por qué |
|---|---|
| Worker separado del request | Un flujo multi-agente tarda de segundos a minutos. Dentro del request, la conexión se corta por timeout |
| RAG como **agente** (no como paso fijo) | El supervisor decide si hace falta. Una pregunta de precios no paga embeddings, y una de garantía no paga reseñas |
| Búsqueda híbrida con RRF | Los términos exactos del dominio (IPX4, LDAC, versiones de firmware) son justo lo que peor resuelven los embeddings |
| Chunks por sección con encabezado contextual | Cada fragmento es autocontenido y citable ("Garantía AudioZen X › Qué no cubre") |
| Ingesta incremental con manifiesto en Redis | Reiniciar no reembebe (plan gratuito), y un documento editado se actualiza solo |
| Conversación = thread del Checkpointer | El historial está donde ya estaba el estado. Sobrevive a reinicios sin otra base de datos |
| Lock por conversación | Sin él, dos preguntas simultáneas sobre el mismo thread se pisan los checkpoints |
| Rúbrica y guardas en código | El LLM decide la ruta, pero las reglas de costo y de completitud no dependen de que el LLM las respete |
| Detección de productos fuera del catálogo | Sin ella, el retriever devuelve la garantía más parecida, de otro producto, y la respuesta parece correcta |
| Errores de herramientas como datos | Una fuente caída no tumba al agente: lo ve y el supervisor decide |
| Imagen única, tres comandos | `api`, `worker` e `ingest` son el mismo código. Se construye una vez y se escala el worker |

## Limitaciones

- Si un worker muere a mitad de un job (`kill -9`), el job queda en `RUNNING`. El checkpoint está, pero falta un proceso que detecte esos jobs y los reencole.
- El email es simulado: se guarda en la lista `outbox` de Redis.
- La estimación de costo del HITL es un modelo lineal calibrado con las trazas del módulo 7. No distingue todavía una pregunta solo de documentación, que es más barata, de una de mercado.
- La detección de productos fuera del catálogo es por patrón: reconoce nombres con número o en CamelCase ("SonicWave 9000", "XB-500"), no un nombre común suelto.
- Las reseñas y los precios son datos de ejemplo en memoria (`app/orchestrator/data/sources.py`). La documentación sí está en una base vectorial real.
