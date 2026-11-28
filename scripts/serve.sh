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
export INKLING_PREFILL_COMPILE=${INKLING_PREFILL_COMPILE:-1} INKLING_MOE_V2=${INKLING_MOE_V2:-1}
export INKLING_FLEX_NEAR=${INKLING_FLEX_NEAR-BLOCK_M=64,BLOCK_N=32,num_warps=4,num_stages=2}
export INKLING_FLEX_FAR=${INKLING_FLEX_FAR-BLOCK_M=128,BLOCK_N=32,num_warps=4,num_stages=2}
export INKLING_CPU_SIMD=${INKLING_CPU_SIMD:-1} INKLING_ROWS_CONV=${INKLING_ROWS_CONV:-1} INKLING_DECODE_ATTN=${INKLING_DECODE_ATTN:-triton}
# compile caches on disk: /tmp is tmpfs on the PC, so the default inductor cache is gone after every reboot
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/inkling/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/inkling/cache/triton}
exec python -m inkling.server --host 127.0.0.1 --port "$PORT" --slots 4 --pool-tokens 2000000 \
  --max-model-len 1048576 --gpu-ctx 16384 --kv int8 --graphs --spec "$@"
