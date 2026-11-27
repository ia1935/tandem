"""Decode drift: teacher-forced logits on the serving decode path, saved for comparison between processes.

  OUT=a.pt python -m tests.decode_drift            # run under different env (e.g. INKLING_COMPILE=0/1)
  python -m tests.decode_drift cmp a.pt b.pt c.pt  # a vs b = noise floor, a vs c = candidate
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

if len(sys.argv) > 1 and sys.argv[1] == "cmp":
    ref = torch.load(sys.argv[2])
    for p in sys.argv[3:]:
        o = torch.load(p)
        a, b = ref.float(), o.float()
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        kl = (la.exp() * (la - lb)).sum(-1)
        agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        print(f"{os.path.basename(p)} vs {os.path.basename(sys.argv[2])}: top1 agree {agree:.3f}  "
              f"KL mean {kl.mean():.2e} max {kl.max():.2e}  max|dlogit| {(a - b).abs().max():.3f}")
    sys.exit()

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.tokenizer import Chat  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
w = load_weights(ck, cfg, [torch.device("cuda:1"), torch.device("cuda:0")], 13, log=lambda *_: None)
m = Model(cfg, w)
m.enable_graphs = True
st = State(cfg, w, HostKVPool(8, 65536, log=lambda *_: None), n_slots=1, gpu_ctx=16384)
s = st.acquire()
text = ("A lighthouse is a tower with a bright lamp and a system of lenses at the top. Its light warns ships "
        "about rocks, reefs and the shore at night or in fog, and each light flashes in its own pattern so "
        "sailors can tell which lighthouse they are looking at. Older lighthouses burned oil or gas, while "
        "modern ones use electric lamps or LEDs, often powered by solar panels and batteries. ") * int(os.environ.get("REP", "40"))
ids = Chat(ck).encode(text)
P = int(os.environ.get("P", "24"))   # e.g. P=2000: decode crosses the 1024-far mirror bucket
for a in range(0, P, 2048):
    m.prefill(st, s, torch.tensor(ids[a:min(P, a + 2048)]))
outs = [m.decode(st, [s], [t])[0].float().cpu() for t in ids[P:P + 120]]
torch.save(torch.stack(outs).half(), os.environ["OUT"])
print("saved", len(outs), "steps")
