"""Grouped prefill MoE vs the per-expert loop on real layers (PC).  python -m tests.test_moe_prefill"""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
ok = True
for L in (0, 7, 21):
    dev = w.layers[L].device
    for T in (37, 2048):
        torch.manual_seed(L * 7 + T)
        u = (torch.randn(T, cfg.hidden, device=dev) * 0.5).to(torch.bfloat16)
        res = {}
        for mode in ("loop", "grouped"):
            os.environ["INKLING_MOE_PREFILL"] = mode
            m.moe(L, u)
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            for _ in range(3):
                y = m.moe(L, u)
            torch.cuda.synchronize(dev)
            res[mode] = (y.float(), (time.perf_counter() - t) / 3)
        a, b = res["loop"][0], res["grouped"][0]
        rel = ((a - b).abs().max() / a.abs().max()).item()
        print(f"L{L} T={T}: rel max diff {rel:.2e}  loop {res['loop'][1] * 1e3:.1f} ms  "
              f"grouped {res['grouped'][1] * 1e3:.1f} ms")
        ok &= rel < 2e-2
print("PASS" if ok else "FAIL")
