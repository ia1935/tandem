# Ceilings: Inkling 2 Mini on 2x RTX 3060 (layer split), this engine

Measured 2026-11-26 (`bench/hw.py`, `bench/hw-2026-11-26.json`):

| | cuda:1 (CPU x16 Gen3) | cuda:0 (chipset x4) |
|---|---:|---:|
| device copy | 329 GB/s | 333 GB/s |
| bf16 GEMM 8192³ | 50.2 TFLOPS | 51.0 TFLOPS |
| H2D / D2H pinned | 13.1 / 13.2 GB/s | **1.45 / 1.63 GB/s** |

Host: Ryzen 5 5600, 62 GB DDR4, read 40.2 GB/s (one sum over 4 GB, 6 threads), copy 22.7 GB/s.
CPU governor `powersave` (amd-pstate; can't change without sudo, so it is the fixed environment).

Bytes per decode token, from the checkpoint's tensor sizes (`bench/ceiling.py`):

| component | GB/token |
|---|---:|
| routed experts (8/128, stored NVFP4/MXFP8, x3 for looped layers) | 1.839 |
| dense: attention projections, router, convs, norms (x3 looped) | 2.617 |
| message gates (passes 2-3) | 0.113 |
| LM head (200,058 x 2304 bf16) | 0.922 |
| **total** | **5.49** |

The two GPUs run one after the other inside a token, so times add: 5.49 GB / 330 GB/s = 16.6 ms.

| metric | practical ceiling |
|---|---:|
| c1 decode, short context | **60 tok/s** |
| c2 aggregate | 92 tok/s (expert union 1-(1-8/128)^2) |
| c4 aggregate | 128 tok/s |
| c1 at 32K / 256K / 1M of host-RAM context (int8 KV 16.5 KiB/token at 40 GB/s) | 33 / 7.9 / 2.2 tok/s |
| prefill, short context (50% of 50 TFLOPS, GPUs in series, 9.2 GFLOP/token) | ~2,700 tok/s |
| prefill mean over 64K / 1M prompt (with attention) | ~2,000 / ~410 tok/s |

KV: global layers only (8 visits x 8 KV heads x 128). int8 + fp32 scales = 16.5 KiB/token:
2M-token pool = 31.5 GiB of host RAM (fits in 62 GB); bf16 would be 61 GiB (does not).

Notes:
- Dense attention weights dominate decode (looped layers are re-read 3 times); batching amortizes them,
  which is why c4 aggregate is 2x c1 even though the expert union grows.
- cuda:0's link is 1.45 GB/s: anything streamed from host RAM to cuda:0 (prefill over host pages for
  layers 17/23) is 9x slower than to cuda:1.
