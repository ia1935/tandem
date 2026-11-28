"""moe_gemv (bits=2) BR x warps x stages on real layers, 8 experts x 1 token, GB/s (PC)."""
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
torch.cuda.set_device(dev)
for L, w in ((0, "w13"), (0, "w2"), (21, "w13"), (21, "w2")):
    p = f"model.llm.layers.{L}.mlp.experts.{w}_weight"
    g = lambda n: f.get_tensor(n).to(dev) if n in f.keys() else None  # noqa: E731
    m = ExpertMatrix(g(p), g(p + "_scale"), g(p + "_amax"), g(p + "_outer_scale_denominator"))
    gb = 8 * (m.codes[0].numel() + m.scale[0].numel()) / 1e9
    res = []
    for BR in (8, 16, 32):
        for warps in (1, 2, 4):
            for stages in (1, 2, 3, 4, 5):
                # rotate over expert sets so each call reads cold weights (no L2 reuse)
                sets = [torch.randperm(128, device=dev)[:8].to(torch.int32) for _ in range(16)]
                x = torch.randn(1, m.cols, device=dev).to(torch.bfloat16)
                xi = torch.zeros(8, device=dev, dtype=torch.int32)
                try:
                    for e in sets[:2]:
                        kernels.moe_gemv(m, x, xi, e, BR, warps, 2, stages)
                    torch.cuda.synchronize(dev)
                    t = time.perf_counter()
                    for _ in range(4):
                        for e in sets:
                            kernels.moe_gemv(m, x, xi, e, BR, warps, 2, stages)
                    torch.cuda.synchronize(dev)
                    dt = (time.perf_counter() - t) / 64
                    res.append((gb / dt, BR, warps, stages))
                except Exception as ex:  # noqa: BLE001
                    pass
    res.sort(reverse=True)
    cur = [r for r in res if r[1:] == (16, 2, 3)]
    print(f"L{L} {w}: best {[f'{r[0]:.0f}GB/s BR{r[1]} w{r[2]} s{r[3]}' for r in res[:4]]}  current {cur[0][0] if cur else '?':.0f}")
