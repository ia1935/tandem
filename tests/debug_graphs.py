"""Graph replay vs eager on two identical states, segment by segment (PC).  python -m tests.debug_graphs"""
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.decode import Carry, Decoder  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Batch, Model  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
sts = [State(cfg, w, HostKVPool(8, 8192, log=lambda *_: None), n_slots=1, gpu_ctx=2048) for _ in range(2)]
ids = torch.arange(1000, 1100)
for st in sts:
    s = st.acquire()
    m.prefill(st, s, ids)
de = Decoder(m, sts[0], graphs=False)
dg = Decoder(m, sts[1], graphs=True)
tok = [5000]
for step in range(4):
    a = de.step([0], tok)
    b = dg.step([0], tok)
    print(step, "max|eager-graph| =", (a - b).abs().max().item(), "argmax", int(a.argmax()), int(b.argmax()),
          "graphs", list(dg.graphs))
# segment-by-segment on the next step
for st in sts:
    for s in [0]:
        st.reserve(s, st.pos[s] + 1)
    st.set_decode_positions([0])
x0 = w.embed[torch.tensor(tok)].to(w.head_device)
batch = Batch([0], [sts[0].pos[0]], [1], st=sts[0], decode=True)
c = Carry(x0)
parts = dg.graphs[(0,)]
src = Carry(x0)
for i, (dev, cin, g, out) in enumerate(parts[:-1]):
    c = c.map(lambda t: t.to(dev))
    c = de._run_seg(batch, c, i)
    with torch.cuda.device(dev):
        for x, y in zip(cin.tensors(), src.tensors()):
            x.copy_(y)
        g.replay()
    torch.cuda.synchronize(dev)
    d = [(p - q).abs().max().item() for p, q in zip(c.tensors(), out.tensors())]
    print("segment", i, dev, "n tensors", len(d), "max diffs", [round(x, 4) for x in d])
    src = out
