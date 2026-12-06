# Performance

Numbers measured on 2x RTX 3060 12 GB (sm_86), Ryzen 5 5600, 62 GB DDR4 (about 40 GB/s read), with the layer split
at 13 and the 2M-token host pool. The ceilings are from the bandwidth arithmetic in
[bench/THEORY.md](../bench/THEORY.md), not from a published number.

## Current numbers

| Metric | Result | Source and notes |
|---|---:|---|
| Decode, 1 stream, 300-token context | 35.8 tok/s | Batched Triton attention + flash-decoding split (PLAN #10-11) |
| Decode, 2 streams, aggregate | 57.2 tok/s | same |
| Decode, 4 streams, aggregate | 82.9 tok/s | same |
| Decode, 1 stream, `--spec`, code prompts | 46.9 tok/s (T=0), 44.7 (T=1) | PLAN #14, median of 3 |
| Decode, 1 stream, `--spec`, agent prompts | 47.4 tok/s (T=0), 43.3 (T=1) | PLAN #14 |
| Decode, 1 stream, `--spec`, prose | 34.8 tok/s (T=0), 35.4 (T=1) | PLAN #14. Speculation does not help prose here. |
| Prefill, 2K prompt | 1136 tok/s | Without `--spec` (PLAN #5) |
| Prefill, 16K prompt | 1032 tok/s | Without `--spec` |
| Prefill, 32K prompt | 988 tok/s | Without `--spec` |
| Prefill with `--spec`, 2K-32K | 940-996 tok/s | Spec takes VRAM, so chunks are smaller (PLAN #14) |

Single-stream decode at long context (from the SIMD host attention step, before the batched Triton attention):

| Context | Decode, 1 stream | Ceiling (bandwidth) |
|---:|---:|---:|
| 24K | 26.0 tok/s | - |
| 32K | 23.5 tok/s | 33 |
| 64K | 16.9 tok/s | - |

These long-context numbers predate the batched Triton attention change, so they are a floor. They have not been
re-measured since.

## Ceilings

From the checkpoint's tensor sizes and the measured bandwidth ([bench/THEORY.md](../bench/THEORY.md)):

| Metric | Ceiling | Reached |
|---|---:|---:|
| Decode, 1 stream, short context | 60 tok/s | 60% |
| Decode, 2 streams, aggregate | 92 tok/s | 62% |
| Decode, 4 streams, aggregate | 128 tok/s | 65% |
| Prefill, short context | ~2,700 tok/s | 42% |

The two GPUs run one after the other inside a token, so their times add. At about 5.5 GB read per token and 330 GB/s,
one token takes about 16.6 ms. The gap to the ceiling is mostly launch and glue work, which is why CUDA graphs and
fused helpers gave the biggest early gains.

## Correctness gates

Every speed change was checked against these. The "floor" is the KL divergence between two eager runs with the
reference settings, so a change counts as noise when its drift is within it.

| Gate | Result |
|---|---|
| HF parity, tiny random model (`tests/test_vs_hf.py`) | Within the bf16 floor |
| Expert formats vs dequantized reference (`tests/test_dequant.py`, `tests/test_kernels.py`) | Pass. NVFP4 relative difference 2.3e-3 |
| Drift, teacher-forced 120 steps | Compile vs eager KL 2.5e-3, top-1 99.2%. Within noise. |
| Chat, streaming, tool call (get_weather) | Pass |
| Passkey, 35K tokens, keys at 50% and 95% | Pass, 47-59 s |
| Soak, 4 concurrent 35K prompts, each with its own passkey | Pass, 212 s wall, pool freed |
| Passkey, 273K tokens | Pass, 861 s (about 317 tok/s prefill). Measured before the latest prefill gains. |
| OpenAI compatibility, 15 checks (official `openai` client) | 15/15 |
| Multi-turn load (3 concurrent 8-turn chats plus a 65K prompt during a decode) | 0 errors, 0 OOM |

Not measured: a full 1M-token request, and decode above 256K. Prefill at 1M extrapolates to more than an hour.

## Method

The optimisation followed the hill-climb method in [docs/DEVELOPMENT.md](DEVELOPMENT.md). Each change was run against a
control, with the same binary before and after, and the reported figure is the median. Noise was about 1-2% on
decode. A change was accepted only if it beat the noise, passed the drift gate, and did not hurt the other metrics.

Results were appended to `bench/ledger.jsonl`, one JSON line per run, with the git hash and the config. The full
dated log, with rejected changes and why, is in [bench/PLAN.md](../bench/PLAN.md).

Some hashes in the ledger refer to commits from before the public history was rewritten, so they no longer exist in
this repository. The configs and numbers are unchanged.

## Rejected

Recorded in [bench/PLAN.md](../bench/PLAN.md). The largest ones:

- Pruning the draft vocabulary to the first 64K ids: acceptance fell from 2.47 to 1.61.
- A 4096-token prefill chunk: out of memory on cuda:1 with four 16K mirrors.
- Expert GEMV pipeline stages: flat at every stage count.
- Mixing decode rows into prefill chunks: little gain, because a 64-token chunk already reads 98% of the experts.
