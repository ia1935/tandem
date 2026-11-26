"""Check our NVFP4/MXFP8 expert decode against transformers' Inkling2LoopDequantizeExperts on real tensors.

  ~/inkling/.venv/bin/python -m tests.test_dequant   (on the PC, needs the checkpoint)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers.core_model_loading import Inkling2LoopDequantizeExperts  # noqa: E402

from inkling.quant import ExpertMatrix  # noqa: E402

CK = os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors")


def main():
    f = safe_open(CK, framework="pt", device="cpu")
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    ok = True
    ids = [0, 7, 127]
    for L in (0, 19, 20, 23):
        for w in ("w13", "w2"):
            p = f"model.llm.layers.{L}.mlp.experts.{w}_weight"
            names = [p, p + "_scale", p + "_amax", p + "_outer_scale_denominator"]
            have = [n for n in names if n in f.keys()]
            t = {n: f.get_tensor(n) for n in have}
            sub = {n: (x[ids] if x.dim() == 3 or n.endswith("_amax") else x) for n, x in t.items()}
            ref = Inkling2LoopDequantizeExperts().convert({n: sub.get(n) for n in names if n in sub},
                                                         names, ["out"])["out"]
            m = ExpertMatrix(t[p].to(dev), t[p + "_scale"].to(dev),
                             t[p + "_amax"].to(dev) if p + "_amax" in t else None,
                             t[p + "_outer_scale_denominator"].to(dev) if p + "_amax" in t else None)
            got = m.dequant(torch.tensor(ids, device=dev)).cpu()
            same = torch.equal(got, ref.to(torch.bfloat16))
            d = (got.float() - ref.float()).abs().max().item()
            print(f"layer {L:2d} {w}: {'nvfp4' if m.nvfp4 else 'mxfp8'} shape {tuple(got.shape)} "
                  f"bit-identical={same} max|d|={d:.3g} absmax={ref.float().abs().max():.3g}")
            ok &= same
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
