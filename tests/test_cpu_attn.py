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


def main():
    torch.manual_seed(0)
    torch.set_num_threads(6)
    nvis, nkv, P, hd, R = 8, 8, 4096, 128, 3
    n_pages = int(os.environ.get("PAGES", "64"))
    K = torch.randn(n_pages, nvis, nkv, P, hd).to(torch.bfloat16)
    V = torch.randn(n_pages, nvis, nkv, P, hd).to(torch.bfloat16)
    q = (torch.randn(nkv, R, hd) * 0.3).to(torch.bfloat16)
    gi, scale = 3, hd ** -0.5
    pages = torch.tensor([[p, 0, P] for p in range(n_pages - 1)] + [[n_pages - 1, 0, 1000]], dtype=torch.int64)
    t0 = time.time()
    m, l, a = ext().cpu_attn(q.float().contiguous(), K, V, gi, pages, scale)
    dt = time.time() - t0
    t0 = time.time()
    m, l, a = ext().cpu_attn(q.float().contiguous(), K, V, gi, pages, scale)
    dt = time.time() - t0
    st = (torch.full((nkv, R), float("-inf")), torch.zeros(nkv, R), torch.zeros(nkv, R, hd))
    for pg, lo, hi in pages.tolist():
        st = merge(st, partial(q.float(), K[pg, gi, :, lo:hi].float(), V[pg, gi, :, lo:hi].float(), scale))
    ref = st[2] / st[1][..., None]
    got = a / l[..., None]
    err = (ref - got).abs().max().item()
    toks = (n_pages - 1) * P + 1000
    gb = toks * nkv * hd * 2 * 2 / 1e9
    print(f"{toks} tokens, one visit: {dt * 1e3:.1f} ms = {gb / dt:.1f} GB/s ; max|err| vs torch fp32 = {err:.2e}")
    print(f"-> est. decode attention at 1M tokens x 8 global visits: {8 * dt * 1e6 / toks:.2f} s/token")
    sys.exit(0 if err < 1e-3 else 1)


if __name__ == "__main__":
    main()
