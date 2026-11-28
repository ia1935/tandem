"""Transient VRAM of one prefill chunk by chunk length and position (PC).  python -m tests.probe_prefill_mem

Prints, per device, the peak allocated above the steady state for chunks of 512/1024/2048 tokens at a few
context positions (mirror only, then host pages past gpu_ctx).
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
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
st = State(cfg, w, HostKVPool(8, 131072, log=lambda *_: None), n_slots=4, gpu_ctx=16384)
ids = torch.randint(1000, 100000, (120000,))
s = st.acquire()
for target in (0, 4096, 16384, 32768, 65536):
    while st.pos[s] < target:
        n = min(2048, target - st.pos[s])
        m.prefill(st, s, ids[st.pos[s]:st.pos[s] + n])
    row = []
    for T in (512, 1024, 2048):
        st.snapshot(s)
        p = st.pos[s]
        for d in devs:
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        base = [torch.cuda.memory_allocated(d) for d in devs]
        m.prefill(st, s, ids[p:p + T])
        peak = [(torch.cuda.max_memory_allocated(d) - b) / 2**20 for d, b in zip(devs, base)]
        st.restore(s, p)
        row.append(f"T={T}: " + "/".join(f"{x:.0f}" for x in peak))
    print(f"pos {target:6d}: transient MiB (cuda:1/cuda:0)  " + "   ".join(row), flush=True)
print("steady:", " ".join(f"{d}: {torch.cuda.memory_allocated(d) / 2**20:.0f}" for d in devs),
      "free:", " ".join(f"{torch.cuda.mem_get_info(d)[0] / 2**20:.0f}" for d in devs))
