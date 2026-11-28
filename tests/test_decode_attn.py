"""Batched Triton decode attention vs the per-slot torch path, 3 slots at different contexts (PC).

  python -m tests.test_decode_attn
Slots prefilled to 300 / 2500 / 9000 tokens (ring only, ring + far mirror). Each step runs once per path from
the same snapshot; logits compared (eager steps, then graph replays).
"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import inkling.model as M  # noqa: E402
from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
w = load_weights(ck, cfg, [torch.device("cuda:1"), torch.device("cuda:0")], 13, log=lambda *_: None)
m = M.Model(cfg, w)
st = State(cfg, w, HostKVPool(8, 65536, log=lambda *_: None), n_slots=3, gpu_ctx=16384)
torch.manual_seed(0)
slots = [st.acquire() for _ in range(3)]
for s, n in zip(slots, (300, 2500, 9000)):
    ids = torch.randint(1000, 100000, (n,))
    for a in range(0, n, 2048):
        m.prefill(st, s, ids[a:a + 2048])
worst, ok = 0.0, True
for graphs in (False, True):
    m.enable_graphs = graphs
    decs = {False: None, True: None}      # one decoder (graph set) per path (FLOOR=1: torch vs torch)
    for step in range(4):
        toks = [1000 + step, 2000 + step, 3000 + step]
        outs = []
        for mode in ((False, False) if os.environ.get("FLOOR") == "1" else (False, True)):
            for s in slots:
                st.snapshot(s)
            pos = list(st.pos)
            M.DEC_ATTN = mode
            m._decoder = decs[mode]
            outs.append(m.decode(st, slots, toks).float())
            decs[mode] = m._decoder
            for s, p in zip(slots, pos):
                st.restore(s, p)
        a, b = outs
        rel = ((a - b).abs().max() / a.abs().max()).item()
        agree = (a.argmax(-1) == b.argmax(-1)).all().item()
        worst = max(worst, rel)
        ok &= agree and rel < 5e-2
        print(f"graphs={graphs} step {step}: rel max diff {rel:.2e} argmax agree {agree}")
        m._decoder = decs[False]
        M.DEC_ATTN = False
        m.decode(st, slots, toks)          # advance
        decs[False] = m._decoder
print(("PASS" if ok else "FAIL") + f" worst {worst:.2e}")
