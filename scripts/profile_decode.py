"""Profile one decode step (after a short prefill).  python -m scripts.profile_decode"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
B = int(os.environ.get("B", "1"))
st = State(cfg, w, HostKVPool(8, 65536, log=lambda *_: None), n_slots=B, gpu_ctx=8192)
slots = [st.acquire() for _ in range(B)]
for s in slots:
    m.prefill(st, s, torch.arange(100, 400))
for _ in range(3):
    m.decode(st, slots, [1000] * B)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        m.decode(st, slots, [1000] * B)
    for d in devs:
        torch.cuda.synchronize(d)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25))
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
