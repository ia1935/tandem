#!/usr/bin/env bash
# Launch the OpenAI-compatible server on the PC. Usage: scripts/serve.sh [PORT] [extra server args...]
# Suitable as a llama-swap cmd:  /bin/bash /home/<user>/inkling/engine/scripts/serve.sh ${PORT}
set -euo pipefail
PORT=${1:-5902}; shift || true
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID PATH=$HOME/inkling/.venv/bin:$PATH
# accepted levers (bench/best-config.json, bench/PLAN.md)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export INKLING_GEMV=${INKLING_GEMV:-16,2,16,2,2} INKLING_ATTN=${INKLING_ATTN:-flex} INKLING_FAR_FLEX=${INKLING_FAR_FLEX:-1}
export INKLING_MOE_PREFILL=${INKLING_MOE_PREFILL:-grouped} INKLING_STACK=${INKLING_STACK:-1}
export INKLING_COMPILE=${INKLING_COMPILE:-1} INKLING_MIRROR_BUCKET=${INKLING_MIRROR_BUCKET:-1} INKLING_HOST_GRAPH=${INKLING_HOST_GRAPH:-1}
exec python -m inkling.server --host 127.0.0.1 --port "$PORT" --slots 4 --pool-tokens 2000000 \
  --max-model-len 1048576 --gpu-ctx 16384 --kv int8 --graphs "$@"
