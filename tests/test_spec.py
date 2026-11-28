"""Speculative decoding end to end in-process (PC): greedy output vs plain decode, acceptance, tok/s.

  K=3 GEN=200 python -m tests.test_spec
Prefill a chat prompt, snapshot; plain greedy decode GEN tokens (graphs); restore; spec decode GEN tokens.
Greedy is not bit-reproducible on this engine, so the check is: identical tokens up to the first divergence,
then both continuations fluent (printed). Also times both.
"""
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from inkling import spec  # noqa: E402
from inkling.config import load_config  # noqa: E402
from inkling.dspark import Drafter  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.tokenizer import Chat  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
m.enable_graphs = True
NS = int(os.environ.get("SLOTS", "1"))
st = State(cfg, w, HostKVPool(8, 65536 * NS, log=lambda *_: None), n_slots=NS, gpu_ctx=16384)
dr = Drafter(ck, cfg, w, devs[1], n_slots=NS, ctx=int(os.environ.get("DCTX", "4096")))
RANDK = os.environ.get("RANDK") == "1"
import random  # noqa: E402
random.seed(0)
K, N = int(os.environ.get("K", "3")), int(os.environ.get("GEN", "200"))
chat = Chat(ck)
prompt = os.environ.get("PROMPT", "Write a Python function that checks whether a string is a palindrome, with a "
                        "short explanation and two examples.")
ids = chat.encode(chat.render([{"role": "user", "content": prompt}], reasoning_effort="low"))
for _ in range(int(os.environ.get("SLOT", "0"))):
    st.acquire()
s = st.acquire()
m.capture_at = set(dr.taps[:-1])
m.capture = {}
lg = None
for a in range(0, len(ids), 2048):
    lg = m.prefill(st, s, torch.tensor(ids[a:a + 2048]))
    dr.store_context(s, torch.stack([m.capture[t].to(devs[1]) for t in dr.taps], 1), a)
m.capture = None
first = int(lg[-1].argmax())
p0 = st.pos[s]
st.snapshot(s)
sync = lambda: [torch.cuda.synchronize(d) for d in devs]  # noqa: E731

# plain greedy
ref, tok = [first], first
for i in range(N):
    if i == 8:
        sync()
        t0 = time.perf_counter()
    tok = int(m.decode(st, [s], [tok])[0].argmax())
    ref.append(tok)
sync()
t_ref = (N - 8) / (time.perf_counter() - t0)
st.restore(s, p0)

# speculative
dec = m._decoder
dec.taps = set(dr.taps[:-1])
out, tok, steps, acc = [first], first, 0, []
t0 = None
while len(out) < N + 1:
    if steps == 4:
        sync()
        t0, n0 = time.perf_counter(), len(out)
    p = st.pos[s]
    tm = [time.perf_counter()]
    k = random.randint(0, 4) if RANDK else K
    drafts = dr.draft(s, tok, p, k) if k else []
    sync(); tm.append(time.perf_counter())
    logits, b = dec.verify(s, [tok] + drafts)
    n_acc, nxt = spec.accept(logits, drafts, float(os.environ.get("TEMP", "0")))
    sync(); tm.append(time.perf_counter())
    n = n_acc + 1
    spec.commit(st, cfg, s, b, n, p)
    sync(); tm.append(time.perf_counter())
    dr.store_context(s, spec.feats(b, dr.taps, n, devs[1]), p)
    sync(); tm.append(time.perf_counter())
    if steps >= 4:
        phase = [a + (y - x) * 1e3 for a, x, y in zip(phase, tm, tm[1:])] if steps > 4 else \
            [(y - x) * 1e3 for x, y in zip(tm, tm[1:])]
    out += drafts[:n_acc] + [nxt]
    tok = nxt
    steps += 1
    acc.append(n_acc + 1)
sync()
t_spec = (len(out) - n0) / (time.perf_counter() - t0)
same = 0
while same < min(len(ref), len(out)) and ref[same] == out[same]:
    same += 1
print(f"K={K}: accept len {sum(acc) / len(acc):.2f} over {steps} steps; identical prefix {same}/{N + 1} tokens")
print(f"plain {t_ref:.1f} tok/s | spec {t_spec:.1f} tok/s (synced per phase)")
print("ms/step: draft {:.1f} verify+accept {:.1f} commit {:.1f} store_context {:.1f}".format(*[x / (steps - 4) for x in phase]))
print("ref :", repr(chat.decode(ref[:120])))
print("spec:", repr(chat.decode(out[:120])))
