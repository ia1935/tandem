"""Triton expert kernels vs the reference LUT dequant on real checkpoint tensors (PC only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from inkling import kernels  # noqa: E402
from inkling.quant import ExpertMatrix  # noqa: E402

CK = os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors")


def main():
    f = safe_open(CK, framework="pt", device="cpu")
    dev = torch.device("cuda:0")
    ok = True
    for L in (0, 21):
        for w in ("w13", "w2"):
            p = f"model.llm.layers.{L}.mlp.experts.{w}_weight"
            g = lambda n: f.get_tensor(n).to(dev) if n in f.keys() else None  # noqa: E731
            m = ExpertMatrix(g(p), g(p + "_scale"), g(p + "_amax"), g(p + "_outer_scale_denominator"))
            ids = torch.tensor([3, 64, 127, 3], device=dev)
            codes = m.codes
            m.codes = m.codes.cpu(); m.scale = m.scale.cpu()
            fac = m.factor
            if fac is not None:
                m.factor = fac.cpu()
            ref = m.dequant(ids.cpu()).to(dev)                       # torch LUT path on CPU
            m.codes, m.scale, m.factor = codes, g(p + "_scale").view(torch.uint8), fac
            got = kernels.dequant(m, ids.to(torch.int32))
            same = torch.equal(got, ref)
            x = torch.randn(2, m.cols, device=dev).to(torch.bfloat16)
            xi = torch.tensor([0, 1, 0, 1], device=dev, dtype=torch.int32)
            yr = torch.einsum("prk,pk->pr", ref.float(), x[xi.long()].float())
            import time
            big = torch.arange(8, device=dev, dtype=torch.int32)
            gb = 8 * (m.codes[0].numel() + m.scale[0].numel()) / 1e9
            for bits in (1, 2):
                y = kernels.moe_gemv(m, x, xi, ids.to(torch.int32), bits=bits)
                rel = ((y - yr).abs().max() / yr.abs().max()).item()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(50):
                    kernels.moe_gemv(m, x[:1], torch.zeros(8, device=dev, dtype=torch.int32), big, bits=bits)
                torch.cuda.synchronize()
                dt = (time.time() - t0) / 50
                print(f"L{L} {w} {'nvfp4' if m.nvfp4 else 'mxfp8'} bits={bits}: dequant bit-identical={same} "
                      f"gemv rel err={rel:.1e}  8-expert gemv {dt * 1e3:.3f} ms ({gb / dt:.0f} GB/s)")
                ok &= same and rel < (1e-3 if bits < 2 else 5e-3)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
