#!/usr/bin/env bash
# Launch the OpenAI-compatible server on the PC. Usage: scripts/serve.sh [PORT] [extra server args...]
# Suitable as a llama-swap cmd:  /bin/bash /home/<user>/inkling/engine/scripts/serve.sh ${PORT}
set -euo pipefail
PORT=${1:-5902}; shift || true
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$HOME/inkling/.venv/bin:$PATH
exec python -m inkling.server --host 127.0.0.1 --port "$PORT" --slots 4 --pool-tokens 2000000 \
  --max-model-len 1048576 --gpu-ctx 16384 --kv int8 --graphs "$@"
