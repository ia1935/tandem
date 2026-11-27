"""Prefix reuse: State.snapshot / restore put a slot back exactly (PC).  python -m tests.test_prefix_reuse

Slot 0: prefill prompt A, snapshot, decode 40 tokens (rings, tails, mirror and pages move on), restore, prefill B.
Slot 1: prefill A then B fresh (same chunk boundaries). The logits after B and 20 greedy decode steps must match
within the noise floor (FLOOR=1 runs both slots fresh; atomics make even that differ, more so past the
mirror: at NA=20000 floor KL mean 6-8e-3, reuse 9-12e-3, top-1 identical in all runs).
"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
w = load_weights(ck, cfg, [torch.device("cuda:1"), torch.device("cuda:0")], 13, log=lambda *_: None)
m = Model(cfg, w)
m.enable_graphs = True
st = State(cfg, w, HostKVPool(8, 131072, log=lambda *_: None), n_slots=2, gpu_ctx=16384)
nA, nB = int(os.environ.get("NA", "3000")), 700
torch.manual_seed(0)
ids = torch.randint(1000, 100000, (nA + nB,))


def prefill(s, x):
    lg = None
    for a in range(0, x.shape[0], 2048):
        lg = m.prefill(st, s, x[a:a + 2048])
    return lg


def tail(s, lg, n=20):
    out = [lg[-1].float().cpu()]
    t = int(lg[-1].argmax())
    for _ in range(n):
        lg = m.decode(st, [s], [t])
        out.append(lg[0].float().cpu())
        t = int(lg[0].argmax())
    return torch.stack(out)


s0, s1 = st.acquire(), st.acquire()
prefill(s0, ids[:nA])
if os.environ.get("FLOOR") != "1":        # FLOOR=1: no snapshot/restore, measures the noise floor
    st.snapshot(s0)
    t = 1234
    for _ in range(40):
        t = int(m.decode(st, [s0], [t])[0].argmax())
    st.restore(s0, nA)
a = tail(s0, prefill(s0, ids[nA:]))
prefill(s1, ids[:nA])
b = tail(s1, prefill(s1, ids[nA:]))
la, lb = a.log_softmax(-1), b.log_softmax(-1)
kl = (la.exp() * (la - lb)).sum(-1)
agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
print(f"NA={nA}: top1 agree {agree:.3f}  KL max {kl.max():.2e} mean {kl.mean():.2e} first {kl[0]:.2e}  max|dlogit| {(a - b).abs().max():.3f}")
ok = agree == 1.0 and kl.mean() < 2e-2     # floor (FLOOR=1) at 20K: KL mean 6-8e-3, max 2-5e-2
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
