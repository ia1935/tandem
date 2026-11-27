# Hill-climb log: inkling-engine on the AI PC

Method: `inference-optimisation` skill. One change per experiment, control/candidate/control, medians of 6
decode samples (48 tokens each, greedy, ~300-token prompts), prefill median of 2 unique prompts.
Harness: `bench/bench.py` (in-process, refuses if llama-swap has a model loaded or GPUs are busy),
queue `bench/queue.sh` (flock), ledger `~/inkling/runs/ledger.jsonl` (copied to `bench/ledger.jsonl`).
Ceilings: `THEORY.md`.

Targets (from the user): 4 streams, shared 1.5-2M-token pool using all RAM + VRAM, prefill and decode.
Quality: lossless except labelled trades; int8 host KV is a labelled lossy trade (needle-gated).

## Experiments

### 2026-11-26 22:11 baseline (dea3e74, eager, int8 host KV, gpu_ctx 16K, chunk 2048, 4 slots)
| run | c1 | c2 agg | c4 agg | prefill 2K | prefill 16K | peak GiB (cuda1, cuda0) |
|---|---:|---:|---:|---:|---:|---|
| base-A | 5.93 | 9.39 | 13.49 | 408 | 325 | 11.13, 10.81 |

c1 = 10% of ceiling, c4 = 11%, prefill = 15%. Profile (earlier): ~55 ms of GPU work per token, rest is
Python/launch overhead -> decode graphs first.
Memory: 4 slots x 16K mirror leaves <0.5 GiB free per card; the allocator hit (recovered) OOMs during
prefill. Constraint for later levers.
| base-B | 6.01 | 9.58 | 13.77 | 408 | 325 | 11.13, 10.81 |

Noise A vs B: c1 1.3%, c4 2.1%.

### 22:29 eager-v2: graph-safe decode path, still eager (b7247c1)
Change: decode attention with fixed shapes (ring near segment, masked mirror far segment, staged host writes,
one flush per step) replacing per-slot variable-length gathers. Prerequisite for graphs.
| run | c1 | c2 | c4 | prefill 2K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| ctl-1 | 6.28 | 10.29 | 15.57 | 407 | 325 |
| ctl-2 | 6.26 | 10.18 | 15.40 | 407 | 325 |
Verdict: kept (c1 +4%, c2 +7%, c4 +13% vs baseline; prefill unchanged). Parity test passes.

### 22:35 graphs (CUDA graphs per device segment, per slot tuple)
graphs-1: **OOM on cuda:1** during the bench's prefill: 240 MiB of private graph pools on top of 4 slots x 16K
mirror (11.13 GiB peak before graphs). Fix (not a separate lever): all graphs share one pool per device.
Functional check before the bench: greedy text identical to eager, logits within the eager-vs-eager
nondeterminism (0.1, index_add atomics).
graphs-2: OOM again (18 MiB in graph pools now, but 448 MiB reserved-unallocated: fragmentation).

### 22:55 expandable_segments (allocator), both arms; graphs vs eager (29aba2d)
| run | c1 | c2 | c4 | prefill 2K | prefill 16K | peak GiB |
|---|---:|---:|---:|---:|---:|---|
| ctl-3 (eager, default alloc) | 6.36 | 10.33 | 15.59 | 407 | 325 | 11.13, 10.81 |
| graphs-exp | **19.18** | **25.74** | **32.56** | 407 | 325 | 11.13, 10.79 |
| eager-exp | 6.43 | 10.43 | 15.76 | 408 | 326 | 11.11, 10.78 |
| graphs-exp-2 (repeat) | 19.18 | 25.74 | 32.47 | 407 | 325 | 11.13, 10.79 |
Verdict: `expandable_segments:True` alone is neutral (+1%, inside noise) but is what lets graphs fit.
Graphs **accepted**: c1 3.0x, c2 2.5x, c4 2.1x vs eager; prefill untouched; greedy text identical.
First sample of c2/c4 includes capture (~10% lower), medians unaffected. c1 now 32% of the 60 tok/s ceiling.
New best: `bench/configs/graphs-exp.json`.

Next decode gap (arithmetic): experts are 1.84 GB/token through a GEMV measured at 78-103 GB/s (NVFP4)
-> ~20 ms of the ~52 ms step; 330 GB/s available.

### 23:29 GEMV tune + FlexAttention prefill (6c0e…, configs best-v1/gemv-tune/flex)
| run | c1 | c2 | c4 | prefill 2K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| ctl-a (best-v1) | 19.20 | 25.73 | 32.51 | 404 | 323 |
| gemv | 19.79 | 27.22 | 34.81 | 404 | 323 |
| ctl-b (best-v1) | 19.18 | 25.73 | 32.54 | 404 | 323 |
| flex (+gemv) | 19.82 | 27.22 | 34.86 | **492** | **447** |
| ctl-c (gemv) | 19.81 | 27.24 | 34.88 | 404 | 323 |
| flex-grouped | OOM (cuda:1, unfused grouped MoE intermediates) | | | | |
GEMV accepted: c1 +3%, c2 +6%, c4 +7% (noise <0.2%). Flex accepted: prefill 2K +22%, 16K +38%, decode unchanged.
Grouped MoE: fused act epilogue + atomic scatter in w2 (no [R,2F] / [R,H] intermediates); re-queued.

### 00:10 far-segment flex, grouped prefill MoE, stacked projections (configs best-v2/far/far-grouped/far-stack)
| run | c1 | c2 | c4 | prefill 2K | prefill 16K | peak GiB |
|---|---:|---:|---:|---:|---:|---|
| ctl-g (best-v2) | 19.77 | 27.30 | 34.83 | 492 | 447 | 11.14, 10.80 |
| far | 19.77 | 27.23 | 34.84 | 492 | 472 | 10.96, 10.62 |
| ctl-h (best-v2) | 19.77 | 27.21 | 34.83 | 492 | 447 | 11.14, 10.80 |
| grouped (+far) | 19.77 | 27.22 | 34.75 | **532** | **518** | 10.96, 10.62 |
| far-2 | 19.79 | 27.25 | 34.87 | 492 | 481 | 10.96, 10.62 |
| stack (+far) | **20.05** | **27.85** | **35.24** | 492 | 481 | 10.98, 10.64 |
| far-3 | 19.79 | 27.24 | 34.86 | 492 | 481 | 10.96, 10.62 |
far: prefill 16K +6-8%, -180 MiB peak (no fp32 logits blocks). grouped: prefill +8%. stack: decode +1-2%.
All accepted -> best-v3 (far + grouped + stack). Earlier grouped OOM was the far-segment logits transient.

### 01:51 fused decode helpers (torch.compile, INKLING_COMPILE) — single-stream decode focus
Profile (CTX 300, B=1, graphs): 49.6 ms/step, 13.9K kernels/step, ~19 ms of elementwise/cast/reduce glue;
experts GEMV 15 ms (122 GB/s), dense cuBLAS 17 ms. Same step at 15K ctx (attention is not the cost).
Fused: router, SwiGLU-capped act, combine, q/k/v prep, gates, convs, depth attention, residual (decode-sized
calls only; prefill stays eager). Drift (teacher-forced, 120 steps): eager vs eager KL 2.0e-3 / top-1 98.3%;
compile vs eager KL 2.5e-3 / top-1 99.2% -> within noise. Parity PASS both ways.
| run | c1 | c2 | c4 | prefill 2K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| ctl-i (best-v3) | 20.06 | 27.79 | 35.12 | 533 | 519 |
| compile | **24.28** | **32.56** | **38.52** | 506 | 520 |
| ctl-j (best-v3) | 20.06 | 27.80 | 35.19 | 533 | 519 |
Accepted (c1 +21%, c2 +17%, c4 +10%). Profile after: 41.1 ms/step, 7.5K kernels. First c2/c4 sample includes
a one-time compile per batch size -> server warm-up now runs 2..4 concurrent requests. prefill2k -5% is 2
samples; recheck. Next: dense cuBLAS GEMV/GEMM 17 ms (2.6 GB -> 8 ms at 330 GB/s), experts GEMV 15 ms.

### 02:09 expert GEMV fast decode (INKLING_GEMV bits=2)
E2M1/E4M3 decoded via an fp16 bit pattern (exact, constant 2^-14 / 2^-8 folded into the block scale), scale
applied once per 16/32 products; weights no longer rounded to bf16 first (NVFP4 rel diff 2.3e-3 vs the
bf16-rounded reference; MXFP8 identical). Isolated 8-expert GEMV: NVFP4 125 -> 245-264 GB/s, MXFP8
195 -> 317-322 GB/s (ceiling ~330). Drift: floor KL 1.65e-3 / top-1 99.2%, fast 1.95e-3 / 98.3% -> noise.
| run | c1 | c2 | c4 | prefill 2K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| ctl-k (compile) | 24.28 | 32.58 | 38.52 | 531 | 520 |
| fast | **29.64** | **42.34** | **53.33** | 531 | 519 |
| ctl-l (compile) | 24.25 | 32.51 | 38.52 | 531 | 519 |
Accepted: c1 +22%, c2 +30%, c4 +38%. Since the session start of this push: c1 20.1 -> 29.6 (+48%).

### 02:23 mirror bucket (INKLING_MIRROR_BUCKET): global decode attention reads a power-of-two bucket of the mirror
Drift across the 1024 bucket boundary (P=1980, 120 steps): floor KL 6.8e-5, bucket 6.4e-5, top-1 100%.
| run | c1 | c2 | c4 | prefill 2K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| ctl-m (best-v4) | 29.63 | 42.34 | 53.28 | 532 | 520 |
| mbucket | **32.47** | **48.54** | **63.46** | 531 | 519 |
| ctl-n (best-v4) | 29.60 | 42.32 | 53.41 | 531 | 519 |
Accepted: c1 +10%, c2 +15%, c4 +19% (short context; no gain once the far segment fills the 16K mirror).

### 02:50 serving latency fixes (found via the status page / timings)
- Fused helpers gated by an explicit decode flag (was "<=16 rows", so short prompts hit compiled code and
  recompiled: 10-30 s TTFT). FlexAttention compiled with dynamic shapes (INKLING_FLEX_DYNAMIC=1): new prompt
  lengths no longer recompile (was 1-10 s). A/B: prefill 2K 533 -> 564, 16K 519 -> 513, decode unchanged.
- Through llama-swap after: TTFT 0.25-0.55 s for 14-32 token prompts, decode 31.6-31.9 tok/s single stream.
- bench longdecode now warms 4 steps before timing (captures were inside the 24 timed steps).
Single-stream decode by context (steady state): 300: 32.5 | 8K: 30.9 | 16K: 29.6 | 32K: 5.9 | 64K: 4.4 tok/s.
Past ~17K the far segment leaves the GPU mirror: decode drops to eager + CPU host attention (~12 ms at 32K,
but the eager step alone is ~136 ms vs 34 ms graphed). Next: split graphs around the host-attention call.

### 04:45 decode past the GPU mirror: CUDA-graph host node (INKLING_HOST_GRAPH)
User data: 1 stream, 16K prompt 29 tok/s, 21-28K prompt 6.2-6.8 tok/s (eager + CPU attention past gpu_ctx).
Host attention now runs inside the graph: D2H q + GPU partial into pinned buffers, cuLaunchHostFunc runs the
C++ attention over the slot's host pages (position + page table read from pinned arrays at replay), H2D back.
Drift at 18K (all steps on host): floor KL 6.0e-5, host graph 1.1e-4, top-1 100%. Needle 35K (both keys in
host RAM) PASS; soak 4 x 35K PASS (363 s wall, was 421 s).
| ctx | eager host (before) | host graph |
|---|---:|---:|
| 24K | 6.58 | **22.16** |
| 32K | 5.89 | **17.51** |
| 64K | 4.40 | **10.23** |
Accepted (serve.sh default). Now bound by CPU attention: int8 host path 8.6 GB/s vs bf16 18.8 GB/s
(tests/test_cpu_attn) -> next lever is a SIMD int8 kernel.

### Serving fixes from the same session
- Scheduler starved decode while long prompts prefilled (one 2K chunk ~4 s per decode step: 0.1 tok/s).
  Now: while anything decodes, prefill uses 512-token chunks and only runs when decode had its time share
  (--decode-share 0.5). Soak shows ~8 tok/s decode + ~205 tok/s prefill concurrently.
- Engine thread died on a prefill OOM and the server hung. Loop errors are now logged and fail only the
  affected requests (OpenAI error object); a prefill OOM restarts that prompt from 0 with half the chunk
  (State.reset; tests/test_prefill_rollback). Flex rel-bias kept bf16 (-96 MiB per 2K chunk).
- Status-page prefill rate aliased between ~400 and ~800 (2K chunks landing in a 5 s window); rates now
  spread each chunk over its duration.
