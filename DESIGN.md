# inkling-engine: Inkling 2 Mini on 2x RTX 3060 with a RAM-backed KV pool

Goal: serve thinkingmachines/Inkling-2-Mini (original NVFP4/MXFP8 checkpoint, no GGUF)
with a shared 1.5–2M-token KV pool across up to 4 streams, OpenAI-compatible API.

## Hardware (probed 2026-11-26)
- Ryzen 5 5600 (6C/12T), 62 GB DDR4 dual-channel (~40 GB/s), B450 AORUS PRO WIFI
- GPU1: 3060 12 GB, CPU PCIe Gen3 x16 (~13 GB/s)
- GPU0: 3060 12 GB, chipset slot x4 (likely Gen2, ~2 GB/s), no NVLink, P2P = PHB
- Driver 595.91, sm_86, Docker + nvidia CDI, Ubuntu 26.04, 60 GB disk free
- Checkpoint: ~/inkling/ckpt on the rig

## Model facts (config.json)
- 24 layers, hidden 2304, 24 Q heads / 8 KV heads, head_dim 128, 128 experts top-8
- Sliding window 1024 on 20 layers; global layers = 5, 11, 17, 23
- Loop: layers 6–17 run 3 passes -> global KV applications per token = 1 + 3*2 + 1 = 8
- Global KV per token: bf16 32 KB, int8 (+scales) ~17 KB
- 2M pool: int8 ~34 GB (fits RAM), bf16 64 GB (does not)

## Why custom
vLLM (incl. Ampere forks) needs all live KV in VRAM: ~100K tokens max here.
Only the 4 global layers grow with context, so they are the only thing moved to RAM.

## Architecture
- Weights: pipeline split, not TP. Layers 0–11 on GPU1 (x16), 12–23 on GPU0.
  Only the 2304-wide hidden state crosses PCIe (3 crossings per loop pass) — the x4 link can handle it.
  Experts NVFP4 dequant-to-bf16 via Humming/Marlin sm_86 kernels (reuse from Ampere vLLM ports). Drop vision tower at first.
- Sliding-window KV: ring buffer per stream on GPU (1024 tokens x 20 layer-apps, ~160 MB/stream).
- Global KV: paged int8 pool in pinned host RAM (block 256 tokens), shared across streams, LRU prefix reuse.
- Decode attention for global layers: CPU (AVX2, 12 threads) over int8 KV, only q/out cross PCIe.
  Bandwidth-bound: ~1 s per token per 1M tokens of live context (expect ~1 tok/s/stream at 1M, fast when short).
- Prefill attention for global layers: GPU1 streams KV blocks from RAM (flash-attn style, chunk 4K).
  1M-token prefill estimate: 30–45 min. Short prompts are normal speed.
- Scheduler: 4 slots, continuous batching for the GPU parts, chunked prefill interleaved with decode.
- API: OpenAI /v1/chat/completions + streaming, registered in llama-swap as `inkling-2m`.

## Milestones (each one verified on the rig before moving on)
0. Checkpoint downloaded. Reference forward pass (HF/vLLM-fork code) at 4K context to produce golden logits.
1. Loader + pipeline-split forward on 2 GPUs, all-GPU KV, matches golden logits (KLD < 0.01).
2. Global-layer KV moved to host int8 pool + CPU decode attention; logits still match at 32K.
3. GPU streamed prefill from host pool; 256K then 1M single stream; measure tok/s.
4. 4-slot scheduler + shared pool accounting (2M budget); OpenAI server; llama-swap entry.
5. Optional: DSpark speculative decoding (mtp.safetensors), vision tower.

## Status (2026-11-27)
Done and verified on the PC:
- Engine in PyTorch + Triton + C++ (`inkling/`); HF parity within the bf16 noise floor (`tests/test_vs_hf.py`).
- Experts in stored NVFP4/MXFP8: decode GEMV and prefill grouped GEMM decode in-kernel (tested vs dequant).
- Host KV pool int8, 2,002,944 tokens (31.5 GiB pinned), shared by 4 slots; GPU mirror 16K/slot.
- CUDA-graph decode, FlexAttention prefill (near + far segments), stacked attention projections.
- OpenAI server (`scripts/serve.sh`): chat, streaming, tool calls, 4 concurrent streams.

Gates (server, 2M pool, `bench/gates.py`):
| gate | result |
|---|---|
| chat + streaming | pass |
| tool call (get_weather Paris) | pass |
| needle 35K, keys at 50% / 95% | pass, 105 s |
| soak 4 x 35K concurrent, own passkey each | pass, 421 s wall, pool freed |
| needle 273K, keys at 50% / 95% | pass, 861 s (~317 tok/s prefill) |

Bench (short context, `bench/PLAN.md`): c1 32.5, c2 48.5, c4 64.3 tok/s aggregate; prefill 564 tok/s (2K),
513 tok/s (16K). Start: c1 5.9, c4 13.5, prefill 408 / 325.
Single-stream decode by context: 8K 30.9, 16K 29.6, 24K 22.2, 32K 17.5, 64K 10.2 tok/s (past ~17K the far
segment is in host RAM; CPU attention runs as a CUDA-graph host node).
Monitoring: status page at the server root (llama-swap: /upstream/inkling-2m/), JSON at /stats, request
lifecycle in the server log (llama-swap Logs), per-request speeds in llama-swap Activity.

Not measured: a full 1M-token request (prefill extrapolates to >1 h), decode speed at >256K.
OpenAI Chat Completions: `tests/test_openai_compat.py` (official `openai` client through llama-swap) 15/15:
model echo, developer/system roles, text part arrays, max_completion_tokens, stop, streaming + include_usage,
tool calls (plain + streamed + result round trip), tool_choice none, reasoning_content, seed, OpenAI error
objects. Not supported: n>1, images, logprobs, forced tool_choice. Minimum effort still reasons (model card).
Served as `inkling-2m` in llama-swap; dashboard = llama-swap UI Activity (`docs/llama-swap.md`).

Next: SIMD int8 host attention (CPU-bound past 17K); prefix reuse across chat turns (TTFT).

## Risks
- Speed at long context is set by DDR4 bandwidth; no way around it on this box.
- GPU0 chipset link: keep it off the KV streaming path.
- No reference sm_86 NVFP4 kernel in upstream; depends on community Humming/Marlin code.
- Disk: 60 GB free; no Docker vLLM image needed if we build our own.
