# Architecture

How Tandem serves Inkling 2 Mini on two 12 GB GPUs with a 2M-token KV pool. The decisions and their reasoning are
in [DESIGN.md](../DESIGN.md). This file describes what the code does now.

## Model and memory budget

| | Value |
|---|---|
| Layers | 24, hidden 2304, 24 query heads, 8 KV heads, head dim 128 |
| MoE | 128 experts, top-8 per token; NVFP4 on layers 0-19, MXFP8 on layers 20-23 |
| Attention | sliding window 1024 on 20 layers; global on layers 5, 11, 17, 23 |
| Loop | layers 6-17 run three passes per token |
| Global KV per token | 8 applications x 8 KV heads x 128 dims |
| Global KV, int8 + fp32 scales | 16.5 KiB per token |
| 2M-token pool | 31.5 GiB pinned host RAM (bf16 would be 61 GiB, which does not fit) |

Only the global layers grow with context, so they are the only KV that goes to host RAM. Sliding-window KV is bounded
by the window and stays on the GPU.

## Layer split across two GPUs

Pipeline split, not tensor parallel. The default `--split 13` puts layers 0-12 on cuda:1 (the x16 slot) and 13-23 on
cuda:0 (the chipset x4 slot). A decode step visits the GPUs in order:

```
[cuda:1 layers 0-12, pass 1] [cuda:0 13-17] [cuda:1 6-12, pass 2] [cuda:0 13-17] ... [cuda:0 18-23] [cuda:1 head]
```

Only the 2304-wide hidden state and small per-pass bookkeeping cross PCIe. The x4 link runs at about 1.45 GB/s, so
nothing that streams KV may go to cuda:0. Host-to-GPU traffic for the far context goes to cuda:1.

## KV state

Per visit, per slot, on the visit's GPU (`inkling/kv.py`):

- conv tails for the four convolution inputs
- a ring of the last 1024 positions (every local visit, plus the near segment of global visits)
- global visits only: a mirror of the first `--gpu-ctx` positions (default 16384)

Every global position is also written to the host pool. The host pool is the source of truth past the mirror. It is
paged in 256-token blocks, int8 with a per-token-head absmax scale, and registered with CUDA so a 31.5 GiB allocation
is not rounded up. Four slots share one pool.

## Decode attention

Decode attention has two parts, merged with an online softmax:

- **Near and mirror, on the GPU.** `inkling/decode_attn.py` runs one Triton kernel per visit for all slots, covering
  the ring, the mirror (read in a power-of-two bucket) and the attention sink. Long key ranges use a flash-decoding
  split (8 key splits and a combine kernel).
- **Far, on the CPU.** `inkling/csrc/cpu_attn.cpp` (built once with torch's JIT extension builder) reads the int8 host
  pool with AVX2 (`INKLING_CPU_SIMD`). The query goes down with a D2H copy and the partial result comes back.

Both parts run inside CUDA graphs. The host part is a host node (`cuLaunchHostFunc`) that reads its position and page
table from pinned arrays at replay, so graph replay does not need to be re-captured as context grows.

Graphs are captured per slot tuple after one eager step warms cuBLAS and Triton. The number of live graph keys is
capped (LRU) because each one pins driver memory outside PyTorch's allocator. Without the cap, prefill ran out of
memory after a while under multi-turn load.

## Expert weights

The experts are never dequantized to bf16 in memory. The kernels decode the stored format inside the product loop,
because sm_86 has no native FP4 or FP8:

- **Decode GEMV** (`inkling/kernels.py`): E2M1 and E4M3 are decoded through an fp16 bit pattern. The scale is applied
  once per 16 or 32 products. Measured 250-270 GB/s for NVFP4 and about 320 GB/s for MXFP8, against a ceiling of about
  330 GB/s.
- **Prefill grouped GEMM** (`inkling/moe_prefill.py`, `INKLING_MOE_V2`): tokens are sorted by expert and padded per
  expert to 64 rows. The per-expert factor goes in the epilogue, and each tile is one contiguous dot product.

The NVFP4 result differs from a bf16-rounded reference by a relative 2.3e-3. Drift tests show that is within the noise
floor of the bf16 path.

## Prefill

Prompts run in chunks of 2048 tokens (`--chunk`). The helper functions are compiled with dynamic shapes, so new prompt
lengths do not recompile. Attention uses FlexAttention, with separate kernel tiles for the near segment and the far
segment (`INKLING_FLEX_NEAR`, `INKLING_FLEX_FAR`). Before each chunk the engine checks VRAM. If the chunk would not
fit, it drops graphs first, then halves the chunk. An out-of-memory error restarts that prompt from 0 with half the
chunk, so one request failing does not stop the engine (`tests/test_prefill_rollback.py`).

## Scheduler and requests

One engine thread owns both GPUs (`inkling/server.py`). Each loop iteration:

1. Admits waiting requests into free slots if the pool has room for the prompt plus `max_tokens`.
2. Runs one prefill chunk for one prefilling request.
3. Runs one batched decode step for every decoding request.

While other streams decode, prefill uses 512-token chunks (`--shared-chunk`) and runs only when decode has had its
share of GPU time (`--decode-share 0.5`). So a stream at about 36 tok/s runs at about half that speed while another
prompt prefills.

Errors in the loop are logged, and only the affected requests fail, with an OpenAI-style error object.

## Prefix reuse

When a request finishes, its slot is parked with its live state, plus a snapshot of rings and tails at the end of the
prompt. The next request that shares a prefix of at least `--min-reuse` (512) tokens continues from the longest
parked prefix. Measured: TTFT on a 9.7K-token chat turn drops from 8-11 s to 0.3-0.75 s. Passkey recall after reuse
was 3 of 3.

## Speculative decoding (`--spec`)

The DSpark drafter (`inkling/dspark.py`, ported from vLLM's Inkling 2 DSpark) proposes a block of tokens after the
last sampled token. Three steps run on the decode graphs:

1. **Draft:** the drafter runs in two CUDA graphs. Its context ring is 1040 positions per slot (`--draft-ctx`).
2. **Verify:** the target runs the proposed tokens through the decode graphs. Nothing is written; K/V and conv inputs
   are stashed.
3. **Commit:** the accepted prefix is written to the ring, mirror and tails, and the host pool is written in one batch.

`--spec-kmax` (default 4) caps the draft length. `KController` picks the length each step from measured costs. Turned
on, it raised code and agent decoding from about 36 to 47 tok/s at temperature 0, and left prose unchanged. The
drafter takes about 500 MiB of VRAM on cuda:0.

## Code map

| Path | Role |
|---|---|
| `inkling/server.py` | OpenAI-compatible HTTP server, web UI host, engine thread, scheduler |
| `inkling/weights.py` | Loads the checkpoint onto the two GPUs and host RAM (token embedding) |
| `inkling/config.py` | Reads `config.json` |
| `inkling/model.py` | Forward pass, visit by visit (follows the upstream `modeling_inkling2_loop.py`) |
| `inkling/decode.py` | Decode steps as per-device segments; CUDA graph capture and replay |
| `inkling/attention.py` | Relative-bias and sink attention with online-softmax merging across key segments |
| `inkling/decode_attn.py` | Batched Triton decode attention |
| `inkling/kv.py` | Slot state and the shared host pool |
| `inkling/kernels.py` | Triton GEMV kernels for the stored expert formats |
| `inkling/quant.py` | NVFP4 and MXFP8 expert weights as stored |
| `inkling/moe_prefill.py` | Grouped prefill MoE GEMM |
| `inkling/cpu_attn.py`, `inkling/csrc/cpu_attn.cpp` | AVX2 int8 host attention |
| `inkling/spec.py`, `inkling/dspark.py` | Speculative decoding: draft, verify, commit |
| `inkling/monitor.py` | Request tracking, `/stats`, log lines |
| `inkling/ui/index.html` | Web UI: chat and live monitor |
