#!/usr/bin/env bash
# Carril GPU en Linux: por cada modelo llamacpp arranca llama-server, espera a que responda, ejecuta el banco en Docker contra el y lo para.
#   ./scripts/run_gpu.sh evaluation                 # fase (validation|screening|evaluation|latency)
#   ARMS="none ambas" ./scripts/run_gpu.sh evaluation   # configuraciones de RAG (por defecto ARMS=all: sin RAG + todos los brazos)
#   RUNS=1 LIMIT=20 MODELS="gemma-3-1b" ./scripts/run_gpu.sh evaluation
# Variables: LLAMA_SERVER (ruta del binario, por defecto llama-server), PORT (8080), MODELS (lista separada por espacios).
set -euo pipefail
PHASE="${1:?uso: run_gpu.sh <fase>}"
cd "$(dirname "$0")/.."
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
PORT="${PORT:-8080}"
MODELS="${MODELS:-lfm2-350m gemma-3-1b llama-3.2-1b qwen3-1.7b}"
mkdir -p results/logs
set -a; [ -f .env ] && . ./.env; set +a      # BENCH_PROFILE y claves; Docker lo lee tambien via env_file
for m in $MODELS; do
  echo "=== $m ==="
  args=$(docker compose run --rm -T bench serve-cmd --model "$m" --port "$PORT" | tail -n 1)
  # shellcheck disable=SC2086
  $LLAMA_SERVER $args > "results/logs/llama-server-$m.log" 2>&1 &
  pid=$!
  trap 'kill $pid 2>/dev/null || true' EXIT
  ok=0
  for _ in $(seq 1 180); do
    sleep 2
    kill -0 $pid 2>/dev/null || { echo "llama-server termino: ver results/logs/llama-server-$m.log"; exit 1; }
    if curl -fs "http://localhost:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
  done
  [ $ok = 1 ] || { echo "llama-server no respondio a tiempo"; kill $pid; exit 1; }
  # shellcheck disable=SC2206
  extra=(--arms ${ARMS:-all})
  [ -n "${RUNS:-}" ] && extra+=(--runs "$RUNS")
  [ -n "${LIMIT:-}" ] && extra+=(--limit "$LIMIT")
  docker compose run --rm -T -e "LLAMA_SERVER_URL=http://host.docker.internal:$PORT" bench run --phase "$PHASE" --models "$m" "${extra[@]}"
  kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; trap - EXIT
  sleep 3       # libera la VRAM antes del siguiente modelo
done
echo "Carril GPU terminado."
