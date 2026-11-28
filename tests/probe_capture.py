"""Prefill chunk time with and without drafter feature capture + store_context (PC)."""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.dspark import Drafter  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
st = State(cfg, w, HostKVPool(8, 65536, log=lambda *_: None), n_slots=1, gpu_ctx=16384)
dr = Drafter(ck, cfg, w, devs[1], n_slots=1)
m.capture_at = set(dr.taps[:-1])
ids = torch.randint(1000, 100000, (12288,))
sync = lambda: [torch.cuda.synchronize(d) for d in devs]  # noqa: E731
for rep in range(2):
    for mode in ("plain", "capture"):
        st.release(0) if st.busy[0] else None
        s = st.acquire()
        ts = []
        for a in range(0, 12288, 2048):
            sync()
            t = time.perf_counter()
            if mode == "capture":
                m.capture = {}
            m.prefill(st, s, ids[a:a + 2048])
            if mode == "capture":
                cap, m.capture = m.capture, None
                t1 = time.perf_counter()
                dr.store_context(s, torch.stack([cap[x].to(devs[1]) for x in dr.taps], 1), a)
            sync()
            ts.append(time.perf_counter() - t)
        print(f"{mode}: chunk ms {[round(x * 1e3) for x in ts]}")
