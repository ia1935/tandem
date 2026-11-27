"""Grouped prefill MoE: v1 vs v2 NVFP4 kernel on a real layer (w13, epi 0), accuracy vs a fp32 reference and a
tile sweep for v2 (PC).  T=2048 python -m tests.sweep_moe_v2
"""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

import inkling.moe_prefill as MP  # noqa: E402
from inkling.quant import ExpertMatrix, luts  # noqa: E402

f = safe_open(os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors"), framework="pt", device="cpu")
dev = torch.device("cuda:1")
torch.cuda.set_device(dev)
T, k = int(os.environ.get("T", "2048")), 8
L = int(os.environ.get("L", "0"))
res = {}
for wname in ("w13", "w2"):
    p = f"model.llm.layers.{L}.mlp.experts.{wname}_weight"
    g = lambda n: f.get_tensor(n).to(dev)  # noqa: E731
    m = ExpertMatrix(g(p), g(p + "_scale"), g(p + "_amax"), g(p + "_outer_scale_denominator"))
    torch.manual_seed(0)
    x = (torch.randn(T, m.cols, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(128, device=dev)[:k] for _ in range(T)])
    flops = 2 * T * k * m.rows * m.cols

    # fp32 reference with exact (unrounded) weights for 4 experts
    fp4_pair, e4m3, _ = luts(dev)
    def ref_expert(e):
        codes, scale = m.codes[e].long(), m.scale[e].long()
        vals = fp4_pair[codes].view(m.rows, -1, 16) * e4m3[scale][..., None] * m.factor[e]
        return vals.view(m.rows, m.cols)

    def run(v2, tiles):
        MP.V2 = v2
        BM = tiles[0]
        pr, te, R = MP.plan(idx, 128, BM)
        tok = torch.where(pr >= 0, pr // k, -1)
        fn = lambda: MP.grouped_gemm(m, x, tok, te, *tiles)  # noqa: E731
        y = fn()
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize(dev)
        dt = (time.perf_counter() - t) / 5
        err = 0.0
        for e in range(4):
            rows = (te.repeat_interleave(BM) == e).nonzero().flatten()
            rows = rows[tok[rows] >= 0]
            want = x[tok[rows]].float() @ ref_expert(e).t()
            err = max(err, ((y[rows].float() - want).abs().max() / want.abs().max()).item())
        return dt, err

    base = run(False, MP.TILES[True])
    print(f"{wname} v1 {MP.TILES[True]}: {base[0] * 1e3:.2f} ms ({flops / base[0] / 1e12:.1f} TFLOPS) err {base[1]:.2e}")
    out = []
    for BM in (64, 128):
        for BN in (64, 128):
            for BK in (32, 64, 128):
                for warps in (4, 8):
                    for stages in (2, 3, 4):
                        try:
                            dt, err = run(True, (BM, BN, BK, warps, stages))
                            out.append((dt, err, (BM, BN, BK, warps, stages)))
                        except Exception:  # noqa: BLE001
                            pass
    out.sort()
    for dt, err, tl_ in out[:5]:
        print(f"{wname} v2 {tl_}: {dt * 1e3:.2f} ms ({flops / dt / 1e12:.1f} TFLOPS) err {err:.2e}")
