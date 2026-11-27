"""Time the prefill FlexAttention calls (near local, near global, far block) for one chunk (PC).

  INKLING_FLEX_NEAR="BLOCK_M=64,BLOCK_N=64,num_warps=4,num_stages=2" python -m tests.sweep_flex
One option set per process (options are read once). Prints ms per call.
"""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("INKLING_ATTN", "flex")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import inkling.attention as A  # noqa: E402

dev = torch.device("cuda:1")
torch.cuda.set_device(dev)
T, nh, nkv, hd, ext, W = int(os.environ.get("T", "2048")), 24, 8, 128, 1024, 1024
pos0 = 8192
near_start = pos0 - (W - 1)
S = pos0 - near_start + T
torch.manual_seed(0)
q = (torch.randn(T, nh, hd, device=dev) * 0.1).bfloat16()
Kn = torch.randn(nkv, S, hd, device=dev).bfloat16()
Vn = torch.randn(nkv, S, hd, device=dev).bfloat16()
rel = torch.randn(T, nh, ext, device=dev).bfloat16()
sink = torch.randn(T, nh, device=dev).bfloat16()
qg = A.group_rows(q, nkv, nh // nkv)
Kf = torch.randn(nkv, 4096, hd, device=dev).bfloat16()
R = qg.shape[1]
state = (torch.full((nkv, R), A.NEG, device=dev), torch.zeros(nkv, R, device=dev),
         torch.zeros(nkv, R, hd, device=dev))


def tm(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize(dev)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t) / n * 1e3


loc = tm(lambda: A.near_flex(q, Kn, Vn, rel, sink, pos0, near_start, W, False))
glo = tm(lambda: A.near_flex(q, Kn, Vn, rel, sink, pos0, near_start, W, True))
far = tm(lambda: A.far_flex(qg, Kf, Kf, hd ** -0.5, state, T))
print(f"near={os.environ.get('INKLING_FLEX_NEAR', '')!r} far={os.environ.get('INKLING_FLEX_FAR', '')!r}: "
      f"local {loc:.2f} ms  global-near {glo:.2f} ms  far(4096) {far:.2f} ms "
      f"[far {4 * nh * T * 4096 * hd / far / 1e9:.1f} TFLOPS]")
