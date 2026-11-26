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
