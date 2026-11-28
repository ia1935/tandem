"""Profile one prefill chunk at a given context offset.  CTX=16384 CHUNK=2048 python -m scripts.profile_prefill"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
ctx, chunk = int(os.environ.get("CTX", "4096")), int(os.environ.get("CHUNK", "2048"))
st = State(cfg, w, HostKVPool(8, ctx + chunk + 8192, log=lambda *_: None), n_slots=1,
           gpu_ctx=int(os.environ.get("GPU_CTX", "16384")))
s = st.acquire()
ids = torch.randint(1000, 100000, (ctx + chunk,))
for c in range(0, ctx, chunk):
    m.prefill(st, s, ids[c:c + chunk])
for d in devs:
    torch.cuda.synchronize(d)

# wrap the big pieces so the table groups them
for name in ("moe", "attention"):
    f = getattr(Model, name)

    def wrap(self, *a, _f=f, _n=name, **k):
        with record_function("inkling::" + _n):
            return _f(self, *a, **k)
    setattr(Model, name, wrap)

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=os.environ.get("SHAPES") == "1", with_stack=os.environ.get("STACK") == "1") as prof:
    m.prefill(st, s, ids[ctx:ctx + chunk])
    for d in devs:
        torch.cuda.synchronize(d)
ka = prof.key_averages()
print(ka.table(sort_by="cpu_time_total", row_limit=12, max_name_column_width=40))
print(ka.table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=60))
print(ka.table(sort_by="self_cuda_time_total", row_limit=int(os.environ.get("ROWS", "30")), max_name_column_width=70))

if os.environ.get("SHAPES") == "1":       # copies by shape: GPU time and callers
    rows = []
    for e in prof.key_averages(group_by_input_shape=True, group_by_stack_n=int(os.environ.get("STACK_N", "0"))):
        if e.key in ("aten::copy_", "aten::cat", "aten::index", "aten::index_put_") and e.device_time_total:
            rows.append((e.device_time_total / 1e3, e.count, e.key, str(e.input_shapes)[:120],
                         " < ".join(e.stack[:4]) if e.stack else ""))
    rows.sort(reverse=True)
    for t, c, k, sh, stk in rows[:25]:
        print(f"  {t:7.2f} ms {c:5d}x {k:16s} {sh}  {stk}")
