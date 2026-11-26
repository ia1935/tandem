"""Sweep moe_gemv tile/warps on real layers (8 experts, 1 token) and check exactness (PC)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from inkling import kernels  # noqa: E402
from inkling.quant import ExpertMatrix  # noqa: E402

f = safe_open(os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors"), framework="pt", device="cpu")
dev = torch.device("cuda:0")
for L, w in ((0, "w13"), (0, "w2"), (21, "w13"), (21, "w2")):
    p = f"model.llm.layers.{L}.mlp.experts.{w}_weight"
    g = lambda n: f.get_tensor(n).to(dev) if n in f.keys() else None  # noqa: E731
    m = ExpertMatrix(g(p), g(p + "_scale"), g(p + "_amax"), g(p + "_outer_scale_denominator"))
    ids = torch.tensor([3, 9, 17, 40, 64, 77, 100, 127], device=dev, dtype=torch.int32)
    x = torch.randn(1, m.cols, device=dev).to(torch.bfloat16)
    xi = torch.zeros(8, device=dev, dtype=torch.int32)
    ref = torch.einsum("prk,k->pr", kernels.dequant(m, ids).float(), x[0].float())
    gb = 8 * (m.codes[0].numel() + m.scale[0].numel()) / 1e9
    for bits in ((True, False) if m.nvfp4 else (True,)):
     best = None
     for BR in (8, 16, 32, 64):
        for warps in (1, 2, 4, 8):
            try:
                y = kernels.moe_gemv(m, x, xi, ids, BR=BR, warps=warps, bits=bits)
                err = ((y - ref).abs().max() / ref.abs().max()).item()
                torch.cuda.synchronize(dev)
                t = time.perf_counter()
                for _ in range(50):
                    kernels.moe_gemv(m, x, xi, ids, BR=BR, warps=warps, bits=bits)
                torch.cuda.synchronize(dev)
                dt = (time.perf_counter() - t) / 50
                if err < 1e-4 and (best is None or dt < best[0]):
                    best = (dt, BR, warps)
            except Exception as e:  # noqa: BLE001
                print("fail", BR, warps, type(e).__name__)
     dt, BR, warps = best
     print(f"L{L} {w} {'nvfp4' if m.nvfp4 else 'mxfp8'} bits={bits}: best BR={BR} warps={warps} "
           f"{dt * 1e6:.0f} us = {gb / dt:.0f} GB/s")
