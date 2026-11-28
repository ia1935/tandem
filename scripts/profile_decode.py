"""Profile single-stream decode on the serving path (accepted env from scripts/serve.sh).

  CTX=300 B=1 python -m scripts.profile_decode

Prints (1) graph-decode wall time per step (median of 40), (2) eager-decode GPU kernel time per step, per
device, grouped into kernel families. Graph wall - kernel sum = sync/launch/transfer gaps.
"""
import collections
import os
import statistics
import sys
import time

for k, v in {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "INKLING_GEMV": "16,2,16,2,2",
             "INKLING_ATTN": "flex", "INKLING_FAR_FLEX": "1", "INKLING_MOE_PREFILL": "grouped",
             "INKLING_STACK": "1", "INKLING_COMPILE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

CTX, B = int(os.environ.get("CTX", "300")), int(os.environ.get("B", "1"))
ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
m.enable_graphs = True
st = State(cfg, w, HostKVPool(8, max(65536, CTX * B + 16384), log=lambda *_: None), n_slots=B, gpu_ctx=16384)
slots = [st.acquire() for _ in range(B)]
for s in slots:
    st.reserve(s, CTX + 4096)
    ids = torch.randint(1000, 50000, (CTX,))
    for a in range(0, CTX, 2048):
        m.prefill(st, s, ids[a:a + 2048])


def sync():
    for d in devs:
        torch.cuda.synchronize(d)


def step_times(n):
    ts = []
    for _ in range(n):
        sync()
        t = time.perf_counter()
        m.decode(st, slots, [1000] * B)
        sync()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


step_times(5)
g = step_times(40)
m._decoder.graphs_on = False
step_times(3)
e = step_times(10)
print(f"CTX={CTX} B={B}: graph step {g:.2f} ms = {B * 1e3 / g:.1f} tok/s | eager step {e:.2f} ms")

FAM = [("moe_gemv", "experts GEMV"), ("_gemv", "experts GEMV"), ("gemv", "dense GEMV (cuBLAS)"),
       ("gemm", "dense GEMM (cuBLAS)"), ("cutlass", "dense GEMM (cuBLAS)"), ("xmma", "dense GEMM (cuBLAS)"),
       ("ampere", "dense GEMM (cuBLAS)"), ("Memcpy", "memcpy"), ("memcpy", "memcpy"), ("reduce", "reductions"),
       ("softmax", "softmax"), ("index", "index/gather/scatter"), ("gather", "index/gather/scatter"),
       ("scatter", "index/gather/scatter"), ("cat", "cat/copy"), ("copy", "cat/copy"),
       ("elementwise", "elementwise"), ("vectorized", "elementwise"), ("Memset", "memset"), ("fill", "memset")]
N = 5
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N):
        m.decode(st, slots, [1000] * B)
    sync()
per = collections.defaultdict(collections.Counter)
names = collections.defaultdict(collections.Counter)
count = collections.Counter()
ncount = collections.defaultdict(collections.Counter)
for ev in prof.events():
    if ev.device_type.name != "CUDA":
        continue
    fam = next((f for k, f in FAM if k in ev.name), "other")
    per[ev.device_index][fam] += ev.device_time / 1e3 / N
    names[ev.device_index][ev.name[:150]] += ev.device_time / 1e3 / N
    ncount[ev.device_index][ev.name[:150]] += 1 / N
    count[ev.device_index] += 1 / N
tot = 0
for d in sorted(per):
    s = sum(per[d].values())
    tot += s
    print(f"\ncuda:{d} kernels {s:.2f} ms/step ({count[d]:.0f} launches)")
    for f, v in per[d].most_common():
        print(f"  {v:7.2f} ms  {f}")
    for n, v in names[d].most_common(int(os.environ.get("TOP", "8"))):
        print(f"      {v:6.2f}  {ncount[d][n]:5.0f}x  {n}")
print(f"\nkernel sum {tot:.2f} ms/step vs graph wall {g:.2f} ms -> gaps {g - tot:.2f} ms")

if os.environ.get("SHAPES") == "1":       # dense matmul shapes: GPU time per step and achieved bandwidth
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for _ in range(N):
            m.decode(st, slots, [1000] * B)
        sync()
    rows = []
    for e in prof.key_averages(group_by_input_shape=True):
        if e.key in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::linear") and e.device_time_total:
            rows.append((e.device_time_total / 1e3 / N, e.count / N, e.key, str(e.input_shapes)[:110]))
    rows.sort(reverse=True)
    print("\ndense ops by shape (ms/step, calls/step):")
    for t, c, k, sh in rows[:25]:
        print(f"  {t:6.2f} ms  {c:5.0f}x  {k:11s} {sh}")
