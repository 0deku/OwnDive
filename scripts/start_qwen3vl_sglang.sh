#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
VENV_PY="${VENV_PY:-python3}"
MODEL_DIR="${MODEL_DIR:-/path/to/models/Qwen3-VL-32B-Instruct-FP8}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3-VL-32B-Instruct-FP8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CONTEXT_LEN="${CONTEXT_LEN:-32768}"
MIN_FREE_MIB="${MIN_FREE_MIB:-44000}"
LOG_DIR="${LOG_DIR:-$REPO_DIR/logs}"
mkdir -p "$LOG_DIR"

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "ERROR: Model not found at $MODEL_DIR (missing config.json)" >&2
  exit 1
fi

read -r PICKED_GPU PICKED_TOTAL PICKED_FREE < <(
  if [[ -n "${GPU_ID:-}" ]]; then
    nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits \
      | awk -F',' -v gid="$GPU_ID" '{gsub(/ /,""); if ($1==gid) print $1, $2, $3}'
  else
    nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits \
      | awk -F',' '{gsub(/ /,""); print $1, $2, $3}' \
      | sort -k3 -nr | head -n1
  fi
)

if [[ -z "${PICKED_GPU:-}" ]]; then
  echo "ERROR: Could not select a GPU via nvidia-smi" >&2
  exit 1
fi

if (( PICKED_FREE < MIN_FREE_MIB )); then
  echo "ERROR: Selected GPU $PICKED_GPU only has ${PICKED_FREE} MiB free (< ${MIN_FREE_MIB} MiB required for $SERVED_NAME)." >&2
  exit 1
fi

MEM_FRACTION=$(awk -v free="$PICKED_FREE" -v total="$PICKED_TOTAL" 'BEGIN {
  f = (free - 6000) / total;
  if (f > 0.85) f = 0.85;
  if (f < 0.48) f = 0.48;
  printf "%.2f", f;
}')

echo "Starting SGLang server for $SERVED_NAME"
echo "  GPU: $PICKED_GPU (${PICKED_FREE} / ${PICKED_TOTAL} MiB free)"
echo "  mem-fraction-static: $MEM_FRACTION"
echo "  context-length: $CONTEXT_LEN"
echo "  listen: http://$HOST:$PORT/v1"

export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
export PATH="$(dirname "$VENV_PY"):/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
exec "$VENV_PY" -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --context-length "$CONTEXT_LEN" \
  --mem-fraction-static "$MEM_FRACTION" \
  --trust-remote-code \
  "$@"
