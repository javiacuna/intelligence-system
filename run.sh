#!/usr/bin/env bash
# Starts the whole system with ONE command and checks that it is up.
#
#   ./run.sh                 build and start (Redis, Chroma, Phoenix, ingestion, API, worker) with Gemini
#   ./run.sh --offline       the same without API keys (rule-based model + local embeddings)
#   ./run.sh scenarios       run the 7 traced scenarios against the running system → results/scenarios.md
#                            (--only market hitl: re-run some of them; the others are kept in the report)
#   ./run.sh test            the test suite (local .venv; no service needed)
#   ./run.sh logs            follow the logs of the API and the worker
#   ./run.sh down            stop everything (the volumes keep conversations, vectors and traces)
set -euo pipefail
cd "$(dirname "$0")"


info()  { printf '\033[1;34m▸\033[0m %s\n' "$*"; }
ok()    { printf '\033[1;32m✔\033[0m %s\n' "$*"; }
fail()  { printf '\033[1;31m✘\033[0m %s\n' "$*" >&2; exit 1; }

compose() { docker compose "$@"; }

require_docker() {
  command -v docker >/dev/null || fail "No encuentro docker. Instalá Docker Desktop y abrilo."
  docker info >/dev/null 2>&1 || fail "Docker no está corriendo: abrí Docker Desktop y esperá a que diga 'Running'."
  docker compose version >/dev/null 2>&1 || fail "Falta 'docker compose' (viene con Docker Desktop)."
}

env_value() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- || true; }

API_URL="http://localhost:$(env_value API_HOST_PORT | grep . || echo 8000)"
PHOENIX_URL="http://localhost:$(env_value PHOENIX_HOST_PORT | grep . || echo 6006)"

check_env() {
  if [[ ! -f .env ]]; then
    cp .env.example .env
    info "Creé .env a partir de .env.example"
  fi
  if [[ "${OFFLINE:-0}" == "1" ]]; then
    export EXTRA_ENV_FILE=config/offline.env
    info "Modo offline: modelo determinístico y embeddings locales (sin claves)"
    return
  fi
  local provider; provider="$(env_value LLM_PROVIDER)"
  if [[ "${provider:-gemini}" == "gemini" && -z "$(env_value GOOGLE_API_KEY)" ]]; then
    fail "Falta GOOGLE_API_KEY en .env (o usá ./run.sh --offline para probar sin claves)."
  fi
  if [[ "$(env_value VECTOR_STORE)" == "pinecone" && -z "$(env_value PINECONE_API_KEY)" ]]; then
    fail "VECTOR_STORE=pinecone necesita PINECONE_API_KEY en .env"
  fi
}

wait_for_api() {
  info "Esperando a que la API responda en $API_URL/health ..."
  for _ in $(seq 1 90); do
    if body="$(curl -fsS "$API_URL/health" 2>/dev/null)"; then
      ok "API arriba: $body"
      return 0
    fi
    if compose ps --all --format '{{.Service}} {{.State}} {{.ExitCode}}' 2>/dev/null | grep -qE '^ingest exited [1-9]'; then
      compose logs ingest | tail -20
      fail "La ingesta falló (arriba están sus logs)."
    fi
    sleep 2
  done
  compose logs --tail 30 api worker ingest
  fail "La API no respondió en 3 minutos (arriba están los logs)."
}

up() {
  require_docker
  check_env
  info "Construyendo y levantando los servicios..."
  local log; log="$(mktemp)"
  if ! compose up -d --build 2>&1 | tee "$log"; then :; fi
  if grep -q "port is already allocated\|address already in use" "$log"; then
    local port; port="$(grep -oE '0\.0\.0\.0:[0-9]+' "$log" | head -1 | cut -d: -f2)"
    echo
    fail "El puerto ${port:-?} ya está en uso en tu máquina (otro contenedor o servicio). Ver quién lo usa: docker ps / lsof -i :${port:-PUERTO}. Apagalo o cambiá el *_HOST_PORT correspondiente en .env y corré ./run.sh de nuevo."
  fi
  grep -qi "^Error\|error response from daemon" "$log" && fail "docker compose falló (ver arriba)."
  wait_for_api
  echo
  ok "Listo:"
  echo "   API (Swagger)   $API_URL/docs"
  echo "   Phoenix         $PHOENIX_URL   (proyecto: $(env_value PHOENIX_PROJECT_NAME || true))"
  echo "   Escenarios      ./run.sh scenarios"
  echo "   Logs            ./run.sh logs        Apagar: ./run.sh down"
}

scenarios() {
  require_docker
  # Right after "docker compose up" the API takes a few seconds to start: wait for it instead of failing
  mkdir -p results
  compose ps --services --status running 2>/dev/null | grep -qx api || fail "El sistema no está corriendo: primero ./run.sh"
  wait_for_api
  compose exec api python scripts/run_scenarios.py --api http://localhost:8000 --phoenix http://phoenix:6006 "$@" || status=$?
  ok "Resultados en results/scenarios.md"
  return "${status:-0}"
}

run_tests() {
  local python=".venv/bin/python"
  [[ -x "$python" ]] || fail "Creá el entorno: python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt"
  "$python" -m pytest -q "$@"
}

case "${1:-up}" in
  up)          up ;;
  --offline)   OFFLINE=1 up ;;
  scenarios)   shift; scenarios "$@" ;;
  test)        shift; run_tests "$@" ;;
  logs)        compose logs -f api worker ;;
  down)        compose down ;;
  -h|--help)   sed -n '2,10p' "$0" ;;
  *)           fail "Opción desconocida: $1 (ver ./run.sh --help)" ;;
esac
