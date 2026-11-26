"""Tile sweep for the grouped prefill MoE GEMM (one real NVFP4 and one MXFP8 layer, T=2048) (PC)."""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from inkling.moe_prefill import grouped_gemm, plan  # noqa: E402
from inkling.quant import ExpertMatrix  # noqa: E402

f = safe_open(os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors"), framework="pt", device="cpu")
dev = torch.device("cuda:0")
T, k = 2048, 8
for L in (0, 21):
    p = f"model.llm.layers.{L}.mlp.experts.w13_weight"
    g = lambda n: f.get_tensor(n).to(dev) if n in f.keys() else None  # noqa: E731
    m = ExpertMatrix(g(p), g(p + "_scale"), g(p + "_amax"), g(p + "_outer_scale_denominator"))
    x = (torch.randn(T, m.cols, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(128, device=dev)[:k] for _ in range(T)])
    flops = 2 * T * k * m.rows * m.cols
    res = []
    for BM in (64, 128):
        pr, te, R = plan(idx, 128, BM)
        tok = torch.where(pr >= 0, pr // k, -1)
        for BN in (64, 128):
            for BK in (32, 64, 128):
                for warps in (4, 8):
                    for stages in (2, 3):
                        try:
                            grouped_gemm(m, x, tok, te, BM, BN, BK, warps, stages)
                            torch.cuda.synchronize(dev)
                            t = time.perf_counter()
                            for _ in range(5):
                                grouped_gemm(m, x, tok, te, BM, BN, BK, warps, stages)
                            torch.cuda.synchronize(dev)
                            dt = (time.perf_counter() - t) / 5
                            res.append((dt, BM, BN, BK, warps, stages))
                        except Exception as e:  # noqa: BLE001
                            pass
    res.sort()
    for r in res[:4]:
        print(f"L{L} {'nvfp4' if m.nvfp4 else 'mxfp8'} w13 T={T}: {r[0] * 1e3:.2f} ms ({flops / r[0] / 1e12:.1f} TFLOPS)"
              f" BM={r[1]} BN={r[2]} BK={r[3]} warps={r[4]} stages={r[5]}")
