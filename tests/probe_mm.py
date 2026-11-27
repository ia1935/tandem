"""Probe: cuBLAS bf16 GEMM TFLOPS vs grouped MoE kernel, and padding waste of plan() (PC)."""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from inkling.moe_prefill import plan  # noqa: E402

dev = torch.device("cuda:1")


def tm(fn, n=10):
    fn()
    torch.cuda.synchronize(dev)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t) / n


for M, N, K in ((8192, 8192, 8192), (4096, 4096, 4096), (2048, 2304, 2304), (128, 2304, 1152), (128, 1152, 2304)):
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    t = tm(lambda: a @ b.t())
    print(f"cuBLAS bf16 {M}x{N}x{K}: {2 * M * N * K / t / 1e12:.1f} TFLOPS")
    ah, bh = a.half(), b.half()
    t = tm(lambda: ah @ bh.t())
    print(f"cuBLAS fp16 {M}x{N}x{K}: {2 * M * N * K / t / 1e12:.1f} TFLOPS")
for T in (512, 2048, 4096):
    idx = torch.stack([torch.randperm(128, device=dev)[:8] for _ in range(T)])
    for BM in (32, 64, 128):
        _, _, R = plan(idx, 128, BM)
        print(f"T={T} BM={BM}: rows {R} for {T * 8} pairs -> utilization {T * 8 / R:.2f}")
