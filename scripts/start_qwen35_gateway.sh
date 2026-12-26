#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${VENV_PY:-python3}"
export GATEWAY_HOST="${GATEWAY_HOST:-0.0.0.0}"
export GATEWAY_PORT="${GATEWAY_PORT:-8000}"
export BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
export BACKEND_PORT="${BACKEND_PORT:-8001}"
export IDLE_TIMEOUT_SEC="${IDLE_TIMEOUT_SEC:-300}"
export SESSION_TTL_SEC="${SESSION_TTL_SEC:-60}"
export STARTUP_TIMEOUT_SEC="${STARTUP_TIMEOUT_SEC:-240}"

exec "$VENV_PY" "$SCRIPT_DIR/qwen35_gateway.py"
