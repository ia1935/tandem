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

## 2026-11-27 20:30 – 2026-11-28 02:00: prefill + long-context push (second session)

Start (best-v5 = serve.sh at 894195f, re-measured): c1 32.4, c2 48.7, c4 64.6, prefill 2K 579, 16K 528,
32K 630 tok/s; long decode 24K 21.9, 32K 17.4, 64K 9.9 tok/s.
Prefill profile (2K chunk at 6K ctx, CUDA 3.3 s): MoE grouped 1.19 s (12 TFLOPS), flex 575 ms (4 TFLOPS),
eager depth_attn/rms glue ~0.8 s (fp32 stacks, cats), copies 372 ms.

| # | lever | config | result (median, between two controls) | verdict |
|---|---|---|---|---|
| 1 | prefill helpers compiled, dynamic shapes (INKLING_PREFILL_COMPILE) | pf-compile | 2K 579 -> 710, 16K 528 -> 651; decode same; drift KL 1.7e-4 vs floor 2.5e-4 | accepted |
| 2 | 4096-token prefill chunks | pfc-ch4k | OOM on cuda:1 (4 slots x 16K mirror) | rejected |
| 3 | FlexAttention tiles (INKLING_FLEX_NEAR 64/32/4w/2s, FAR 128/32/4w/2s; sweep tests/sweep_flex) | flex-tiles | local 12.6 -> 5.6 ms, far 18.6 -> 4.9 ms per call; 2K 710 -> 782, 16K 651 -> 707, 32K 630 -> 710; test_flex_attn worst unchanged | accepted |
| 4 | MoE v2 NVFP4 grouped kernel (INKLING_MOE_V2): e2m1*e4m3 exact in bf16 via fp16 bit decode, per-expert factor in the epilogue, contiguous x + one dot; BM 64 (padding util 0.69 -> 0.82 at T=2048) | moe-v2 | w13 14.4 -> 6.2 ms, w2 13.4 -> 3.5 ms (tests/sweep_moe_v2); 2K 782 -> 1073, 16K 733 -> 980, 32K 710 -> 940; err vs fp32 ref 3.4e-3 (v1 4.5e-3); drift KL 3.4e-4 | accepted |
| 5 | flex path: drop unused fp32 rel copy, read rel in place | best-v7 (code) | 2K 1073 -> 1136, 16K 979 -> 1031, 32K 940 -> 987; peak -240 MiB/card | accepted |
| 6 | AVX2 int8 host attention (INKLING_CPU_SIMD), R=3/hd=128 | long-simd | 8.7 -> 34.5 GB/s (tests/test_cpu_attn); decode 24K 21.9 -> 26.0, 32K 17.4 -> 23.5, 64K 9.9 -> 16.9; drift at 19K KL 3.0e-4 vs floor 1.9e-4, top-1 100% | accepted |
| 7 | one-slot decode through the per-row conv helpers (INKLING_ROWS_CONV) | profile_decode x2 each | 31.05 -> 30.78 ms/step (+1%), 84 fewer kernels | accepted (small) |
| 8 | prefix reuse (server --min-reuse 512): parked slots keep live state + snapshot of rings/tails at end of prompt | e2e / multiturn | next turn of a 9.7K chat: TTFT 8-11 s -> 0.3-0.75 s; passkey recall after reuse 3/3; tests/test_prefix_reuse within floor | accepted |
| 9 | decode graph keys capped (INKLING_GRAPH_KEYS=8, LRU) + VRAM check before each prefill chunk (drop graphs, then halve chunk) | bench/workload | see below | accepted (fix) |

Remaining prefill profile after #5 (CUDA 1.65 s per 2K chunk): MoE nv2 512 ms + mxfp8 v1 69 ms, flex 191 ms,
dense mm 190 ms, copies ~150 ms (cross-GPU block transfers 64 ms).

Decode profile (c1, 31 ms/step): LM head 2.7 ms and big projections at 330 GB/s; experts 6.8 ms (272 GB/s);
~7 ms of glue over ~7K kernels; small GEMVs (message gates, router) launch-bound. Bytes floor 16.6 ms. Without
reading fewer bytes per token (speculative decoding, or labelled-lossy dense quant) c1 stays ~32.

### Serving: OOM under real use (found from the user's llama-swap session, fixed)
Symptom: prefill OOM on cuda:1 at the first 2048 chunk of new prompts after a while of multi-turn use; the
recovery restarts the prompt from 0 (losing the prefix reuse). Cause (tests/probe_graph_mem): every decode graph
key (slot tuple x mirror bucket x host) pins ~25-45 MiB of driver memory outside the torch allocator (graph exec
objects); 15 slot tuples alone = +560 MiB, and with buckets the count grows until the ~570 MiB a 2048 chunk needs
(tests/probe_prefill_mem: 0.27-0.29 MiB/token, flat with position) is gone. bench/workload (3 concurrent 8-turn
chats + a 65K prompt during a decode) before the fix: 6 OOM restarts, failed requests; after: 0 OOMs, driver used
flat at 10.65 / 10.20 GiB.

### Decode while a prompt prefills
By design (--decode-share 0.5, shared chunk 512): decode gets half the GPU time, so a stream at ~30 tok/s runs
~15 tok/s while another prompt prefills (bench/workload: 15.7 tok/s during a 65K prefill, which ran at 485 tok/s).
Small chunks cost prefill efficiency; mixing decode rows into prefill chunks does not help much here because a
chunk reads nearly every expert (64 tokens -> 98% of experts).

### Serve path (scripts/serve.sh, llama-swap inkling-2m)
New defaults: PREFILL_COMPILE, MOE_V2, FLEX_NEAR/FAR, CPU_SIMD, ROWS_CONV; compile caches in ~/inkling/cache
(/tmp is tmpfs: cache lost on reboot). Startup: 120 s cold (empty caches), ~60 s warm (prefill compile +11 s).
Gates on the final build: chat, stream, tools, needle 35K (59 s, was 105 s), soak 4 x 35K (212 s, was 363 s): PASS.
Through llama-swap: 9.6K prompt 995 tok/s, next turn 0.75 s, decode 28-30 tok/s.

### STATUS
| metric | session start | now | ceiling |
|---|---:|---:|---:|
| prefill 2K / 16K / 32K | 579 / 528 / 630 | 1136 / 1032 / 988 | ~2,700 |
| decode c1 / c2 / c4 | 32.4 / 48.7 / 64.6 | 32.5 / 48.6 / 64.5 | 60 / 92 / 128 |
| decode 24K / 32K / 64K | 21.9 / 17.4 / 9.9 | 26.0 / 23.5 / 16.9 | - / 33 / - |
Next levers (est.): DSpark speculative decoding (c1 1.5-2x, multi-hour, drafter + verify + rollback);
pipelining the two GPUs for concurrent decode (c2/c4 +10-25%); slot-invariant decode graphs (fewer keys, no
recaptures); MXFP8 v2 grouped kernel + fewer cross-GPU copies in prefill (2-4%).

### 2026-11-28 02:20 DSpark speculative decoding: drafter ported, verify not built (does not pay here)
`inkling/dspark.py` ports vLLM's Inkling2 DSpark draft (3 dense layers over mixed target features, recurrent
Markov head, greedy). `tests/test_dspark_accept.py` (greedy target, simulated verify, 3 prompts, 193 steps):
mean acceptance length 2.38 at 7 drafts (3.06 on code, 1.99 on prose); P(>=1 draft accepted) 57%, P(>=2) 34%,
P(>=3) 22%. Verify cost proxy = measured decode step for B rows (c1 31.0, c2 41.2, c4 62.0 ms): each extra
verified token costs ~10 ms (8 of 128 experts per token barely overlap, plus per-row attention/glue), the
draft ~5 ms (backbone 2 ms, base logits over the 200K-row LM head 2.8 ms, Markov steps).
Projected tok/s: K=1 34.0, K=2 33.4, K=3 31.3, K=7 21.4 vs 32.3 plain -> at most +5% greedy, less with
sampling. Not built further. It becomes worth it only if the per-row decode cost falls toward the expert floor
(~6.8 ms) and the draft LM head is vocab-pruned (~0.5 ms): then K=2 ~ +20%.

### 2026-11-28 02:40-05:00 decode: batched Triton attention, glue cuts, DSpark speculative decoding (built)
| # | lever | result | verdict |
|---|---|---|---|
| 10 | one Triton decode-attention kernel per visit for all slots (ring + far mirror, bias, sink; INKLING_DECODE_ATTN=triton) replacing ~60 small kernels per slot | profile: B=1 31.4 -> 29.6 ms, B=2 41.1 -> 35.1, B=4 62.5 -> 47.4; bench c1 32.8 -> 34.6, c2 48.7 -> 56.2, c4 64.8 -> 82.9; drift KL 1.9e-4 (floor 1.3-2.5e-4) | accepted |
| 11 | flash-decoding split (8 key splits + combine) | c1 34.6 -> 35.8, c2 56.2 -> 57.2, c4 flat; drift at 4K / 15K within floor | accepted |
| 12 | decode positions index_select once per device per forward; message gate forget+gain as one matmul | c1 step 28.5 -> 27.9 ms | accepted |
| 13 | expert GEMV num_stages sweep | NVFP4 250-270 GB/s (ALU bound), MXFP8 316-325 GB/s at any stage count | rejected (flat) |
| 14 | DSpark verify path: Decoder.verify (T tokens of one slot on the decode graphs, nothing written; K/V and conv inputs stashed), spec.commit (accepted prefix -> ring/mirror/tails as CUDA graphs, host pool batched), drafter in two CUDA graphs, adaptive K 0..4 (spec.KController, measured costs) | tests/test_spec code prompt K=3: 36.2 -> 46-51 tok/s; served (bench dec_ab, median of 3): code 36.2 -> 46.9 (T=0) / 35.5 -> 44.7 (T=1), agent 36.3 -> 47.4 / 35.5 -> 43.3, prose 36.3 -> 34.8 / 35.5 -> 35.4 | accepted (`--spec`, serve.sh) |
| 15 | draft vocab pruned to the first 64K ids (+ specials) | acceptance 2.47 -> 1.61 (ids are not frequency ranked enough) | rejected |
| 16 | draft context ring 4096 -> 1040 positions | acceptance same or better (2.78 vs 2.53 on the code prompt), -150 MiB on cuda:0 | accepted |

Spec costs VRAM (drafter 500 MiB + ring on cuda:0, Markov tables ~200 MiB on cuda:1). Prefill then lost 15% to
1024-token chunks and allocator retries; fixed by sizing chunks to the largest multiple of 256 that fits (counting
only a quarter of reserved-but-free memory) and releasing the cache once: prefill with spec 940-996 tok/s vs
980-1000 without. Bugs found and fixed on the way: commit graphs on their own pool -> illegal address on replay
(now share the decoder's pools); dropping every graph left a dead pool handle -> capture assert (pools reset when
the last graph goes); VRAM guard sized for 2048 tokens on short prompts; sampled accept with K=0; a speculative
step that commits past the stop token prevented parking (now parks with the snapshot).
Gates on the spec build: chat, stream, tools, needle 35K (47 s), soak 4 x 35K (218 s): PASS; multi-turn reuse 3/3
with passkeys; bench/workload: 0 errors, 0 OOM.
