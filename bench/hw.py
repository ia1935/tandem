"""Measure the box: GPU copy bandwidth, bf16 GEMM peak, H2D per card, host RAM bandwidth.

  python -m bench.hw          (on the PC, GPUs idle, llama-swap /running empty)
"""
import json
import os
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import torch  # noqa: E402


def timeit(fn, dev=None, n=10):
    fn()
    if dev is not None:
        torch.cuda.synchronize(dev)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if dev is not None:
            torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    out = {}
    for i in range(torch.cuda.device_count()):
        d = torch.device(f"cuda:{i}")
        a = torch.empty(1 << 30, dtype=torch.uint8, device=d)
        b = torch.empty_like(a)
        t = timeit(lambda: b.copy_(a), d)
        bw = 2 * a.numel() / t / 1e9          # read + write
        g = {}
        for n in (4096, 8192):
            x = torch.randn(n, n, device=d, dtype=torch.bfloat16)
            y = torch.randn(n, n, device=d, dtype=torch.bfloat16)
            t2 = timeit(lambda: x @ y, d, 5)
            g[n] = 2 * n ** 3 / t2 / 1e12
        h = torch.empty(1 << 28, dtype=torch.uint8, pin_memory=True)
        t3 = timeit(lambda: a[: h.numel()].copy_(h, non_blocking=True), d)
        h2d = h.numel() / t3 / 1e9
        t4 = timeit(lambda: h.copy_(a[: h.numel()], non_blocking=True), d)
        d2h = h.numel() / t4 / 1e9
        out[f"cuda:{i}"] = {"copy_GBps": round(bw, 1), "bf16_TFLOPS_4096": round(g[4096], 1),
                            "bf16_TFLOPS_8192": round(g[8192], 1), "h2d_GBps": round(h2d, 2),
                            "d2h_GBps": round(d2h, 2)}
        del a, b, x, y, h
        torch.cuda.empty_cache()
    torch.set_num_threads(6)
    src = torch.empty(1 << 31, dtype=torch.uint8)
    src.fill_(1)
    dst = torch.empty_like(src)
    t = timeit(lambda: dst.copy_(src), None, 5)
    out["host_copy_GBps"] = round(2 * src.numel() / t / 1e9, 1)
    f = src[: 1 << 30].view(torch.float32)
    t = timeit(lambda: f.sum(), None, 5)
    out["host_read_GBps"] = round(f.numel() * 4 / t / 1e9, 1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
