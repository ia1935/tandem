"""C++ host-pool attention vs the torch reference path, plus bandwidth (PC).

  python -m tests.test_cpu_attn
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from inkling.attention import merge, partial  # noqa: E402
from inkling.cpu_attn import ext  # noqa: E402


def bench(dtype, n_pages):
    torch.manual_seed(0)
    nvis, nkv, P, hd, R = 8, 8, 4096, 128, 3
    Kf = torch.randn(n_pages, nvis, nkv, P, hd)
    Vf = torch.randn(n_pages, nvis, nkv, P, hd)
    if dtype == "int8":
        Ks, Vs = Kf.abs().amax(-1) / 127, Vf.abs().amax(-1) / 127
        K = torch.round(Kf / Ks[..., None]).clamp(-127, 127).to(torch.int8)
        V = torch.round(Vf / Vs[..., None]).clamp(-127, 127).to(torch.int8)
        Kd, Vd = K.float() * Ks[..., None], V.float() * Vs[..., None]
    else:
        K, V = Kf.to(torch.bfloat16), Vf.to(torch.bfloat16)
        Ks = Vs = torch.empty(0)
        Kd, Vd = K.float(), V.float()
    del Kf, Vf
    q = (torch.randn(nkv, R, hd) * 0.3).float()
    gi, scale = 3, hd ** -0.5
    pages = torch.tensor([[p, 0, P] for p in range(n_pages - 1)] + [[n_pages - 1, 0, 1000]], dtype=torch.int64)
    for _ in range(2):
        t0 = time.time()
        m, l, a = ext().cpu_attn(q, K, V, Ks, Vs, gi, pages, scale)
        dt = time.time() - t0
    st = (torch.full((nkv, R), float("-inf")), torch.zeros(nkv, R), torch.zeros(nkv, R, hd))
    for pg, lo, hi in pages.tolist():
        st = merge(st, partial(q, Kd[pg, gi, :, lo:hi], Vd[pg, gi, :, lo:hi], scale))
    err = (st[2] / st[1][..., None] - a / l[..., None]).abs().max().item()
    toks = (n_pages - 1) * P + 1000
    gb = toks * nkv * hd * 2 * K.element_size() / 1e9
    print(f"{dtype}: {toks} tokens, one visit {dt * 1e3:.1f} ms ({gb / dt:.1f} GB/s) max|err|={err:.1e}; "
          f"1M tokens x 8 visits ~ {8 * dt * 1e6 / toks:.2f} s/token")
    return err < 1e-3


def main():
    torch.set_num_threads(6)
    n = int(os.environ.get("PAGES", "32"))
    ok = bench("bf16", n) and bench("int8", n)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
