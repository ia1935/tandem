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

## Status (2026-11-26)
Done and verified:
- Engine v0 in PyTorch (`inkling/`): full forward (48 visits, loop passes, messages, block residuals,
  dynamic/static convs, relative-bias sink attention), chunked prefill + single-token decode.
- Parity: every visit within transformers' own bf16 noise floor on a tiny random model, across chunked
  prefill, decode, GPU-mirror and host-page tiers (`tests/test_vs_hf.py`); deliberate bugs fail it.
- Experts kept in stored NVFP4/MXFP8; Triton GEMV/dequant bit-identical to transformers' dequant.
- Global KV: host pinned page pool (bf16, 4096-token pages) + per-sequence GPU mirror; decode attention
  over host pages in C++/OpenMP (22 GB/s), prefill streams host pages to the GPU.
- Weights: 8.5 GiB on cuda:1 (layers 0-12 + head), 8.3 GiB on cuda:0 (13-23); embedding in host RAM.

Measured (single stream, greedy):
| case | prefill | decode |
|---|---|---|
| 23-token prompt | - | 6.2 tok/s |
| 16K, 8K on GPU / 8K host | 318 tok/s | 2.8 tok/s (torch CPU attn) |
| 57.6K, 4K GPU / 53K host, passkey at 50% retrieved | 262 tok/s | 3.5 tok/s |

Decode is CPU-launch bound (profile: ~55 ms GPU work per token, the rest Python/launch overhead).

Next:
1. int8 host KV (2M pool needs it: bf16 = 64 GB, int8 ~34 GB).
2. CUDA graphs for decode (per-device segments; host attention between them).
3. 4-slot scheduler with batched decode + OpenAI server + llama-swap entry.
4. Prefill at long context: bigger chunks to amortize host-page streaming; Triton flash kernel.

## Risks
- Speed at long context is set by DDR4 bandwidth; no way around it on this box.
- GPU0 chipset link: keep it off the KV streaming path.
- No reference sm_86 NVFP4 kernel in upstream; depends on community Humming/Marlin code.
- Disk: 60 GB free; no Docker vLLM image needed if we build our own.
