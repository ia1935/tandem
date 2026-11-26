"""Prefill attention: FlexAttention path vs the torch reference path, on the GPU (PC).

Two identical States fed the same random q/k/v chunks for one local and one global visit; outputs compared
chunk by chunk (covers ring, mirror and host-page far segments, sink, relative bias, window mask, tau).
  python -m tests.test_flex_attn
"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

import inkling.attention as A  # noqa: E402
from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.weights import LayerWeights, Weights  # noqa: E402


def main():
    cfg = load_config(os.path.expanduser("~/inkling/ckpt"))
    dev = torch.device("cuda:1")
    layers = [LayerWeights(device=dev) for _ in range(cfg.n_layers)]
    w = Weights(embed=None, embed_norm=None, final_norm=None, final_query=None, unembed=None, msg_queries=None,
                layers=layers, head_device=dev)
    sts = [State(cfg, w, HostKVPool(8, 16384, log=lambda *_: None), n_slots=1, gpu_ctx=3000) for _ in range(2)]
    for st in sts:
        st.acquire()
        st.reserve(0, 12000)
    vis = {"local": cfg.visits[1], "global": cfg.visits[5]}
    nh, nkv, hd, ext = cfg.n_heads, cfg.n_kv, cfg.head_dim, cfg.rel_extent
    torch.manual_seed(0)
    worst = 0.0
    pos = 0
    for T in (700, 1500, 2048, 2048, 2048, 513):
        q = (torch.randn(T, nh, hd, device=dev) * 1.5).bfloat16()
        k = torch.nn.functional.normalize(torch.randn(T, nkv, hd, device=dev), dim=-1).mul(20).bfloat16()
        v = torch.randn(T, nkv, hd, device=dev).bfloat16()
        rel = torch.randn(T, nh, ext, device=dev).bfloat16()
        sink = torch.randn(T, nh, device=dev).bfloat16()
        for name, vv in vis.items():
            outs = []
            for st, mode in zip(sts, ("torch", "flex")):
                os.environ["INKLING_ATTN"] = mode
                outs.append(A.attend(cfg, st, 0, vv, q, k, v, rel, sink, pos).float())
            err = ((outs[0] - outs[1]).abs().max() / outs[0].abs().max()).item()
            worst = max(worst, err)
            print(f"pos {pos:5d} T {T:4d} {name:6s}: rel max diff {err:.2e}")
        pos += T
    print("PASS" if worst < 2e-2 else "FAIL", f"worst {worst:.2e}")


if __name__ == "__main__":
    main()
