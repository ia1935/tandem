"""How much VRAM do decode graphs pin as the set of (slot tuple, mirror bucket) keys grows? (PC)

  python -m tests.probe_graph_mem
Prefills 4 slots, then decodes every non-empty slot subset (15 keys) twice (eager+capture, then replay) and
prints allocated / reserved MiB per device after each new key, then runs one 2048-token prefill chunk and
reports the peak.
"""
import itertools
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
m.enable_graphs = True
st = State(cfg, w, HostKVPool(8, 262144, log=lambda *_: None), n_slots=4, gpu_ctx=16384)
ids = torch.randint(1000, 100000, (40000,))
slots = [st.acquire() for _ in range(4)]
CTX = int(os.environ.get("CTX", "1500"))
for s in slots:
    for a in range(0, CTX, 2048):
        m.prefill(st, s, ids[a:min(CTX, a + 2048)])


def mem():
    out = []
    for d in devs:
        free, total = torch.cuda.mem_get_info(d)
        out.append(f"{d}: alloc {torch.cuda.memory_allocated(d) / 2**20:6.0f} res {torch.cuda.memory_reserved(d) / 2**20:6.0f}"
                   f" driver-used {(total - free) / 2**20:6.0f} non-torch {(total - free - torch.cuda.memory_reserved(d)) / 2**20:5.0f}")
    return " | ".join(out)


print("after prefill:", mem())
for d in devs:
    torch.cuda.reset_peak_memory_stats(d)
n = 0
subs = [sub for k in range(1, 5) for sub in itertools.combinations(slots, k)]
for sub in subs[:int(os.environ.get("KEYS", "15"))]:
    k = len(sub)
    if True:
        for _ in range(2):
            m.decode(st, list(sub), [1000] * k)
        n += 1
        print(f"keys {n:2d} {sub}: {mem()}")
print("graphs:", len(m._decoder.graphs))
s = st.acquire() if not all(st.busy) else slots[0]
for d in devs:
    torch.cuda.reset_peak_memory_stats(d)
m.prefill(st, slots[0], ids[20000:22048])
print("2048 prefill peak:", " | ".join(f"{d}: {torch.cuda.max_memory_allocated(d) / 2**20:.0f} MiB of "
                                        f"{torch.cuda.get_device_properties(d).total_memory / 2**20:.0f}"
                                        for d in devs))
