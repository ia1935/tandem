"""Offline DSpark acceptance (PC): is the drafter port right?  python -m tests.test_dspark_accept

Greedy target generation (eager prefill path, one token at a time, features captured), then a simulated
verify loop: anchor at p, 7 drafts vs the target's next 7 tokens, accept the matching prefix, jump. Prints the
mean acceptance length (accepted drafts + 1 bonus). Published Inkling-2-Mini DSpark: ~3.0-3.7 at 7 drafts.
"""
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
from inkling.tokenizer import Chat  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

ck = os.path.expanduser("~/inkling/ckpt")
cfg = load_config(ck)
devs = [torch.device("cuda:1"), torch.device("cuda:0")]
w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
m = Model(cfg, w)
st = State(cfg, w, HostKVPool(8, 65536, log=lambda *_: None), n_slots=1, gpu_ctx=16384)
dr = Drafter(ck, cfg, w, devs[1], n_slots=1, ctx=int(os.environ.get("DCTX", "4096")))
taps = dr.taps
m.capture_at = set(taps[:-1])
chat = Chat(ck)
prompts = [
    "Write a Python function that checks whether a string is a palindrome, with a short explanation.",
    "Explain how a lighthouse works to a ten year old, in two paragraphs.",
    "List the planets of the solar system in order with one fact about each.",
]
N = int(os.environ.get("GEN", "160"))
tot_steps = tot_tok = 0
for prompt in prompts:
    ids = chat.encode(chat.render([{"role": "user", "content": prompt}], reasoning_effort="none"))
    s = st.acquire()
    dr.reset(s)
    feats = []

    def run(x):
        m.capture = {}
        lg = m.prefill(st, s, torch.tensor(x))
        f = torch.stack([m.capture[t].to(devs[1]) for t in taps], 1)    # [T, 4, H]
        m.capture = None
        return lg, f
    lg, f = run(ids)
    p0 = len(ids)
    dr.store_context(s, f, 0)
    toks, F_ = [int(lg[-1].argmax())], []
    t0 = time.time()
    for _ in range(N):
        lg, f = run([toks[-1]])
        F_.append(f)
        toks.append(int(lg[-1].argmax()))
    gen_s = time.time() - t0
    # simulated verification; context K/V for committed positions only, as the server will
    i, steps, acc = 0, 0, []
    while i + 8 < len(toks):
        d = dr.draft(s, toks[i], p0 + i)
        k = 0
        while k < 7 and d[k] == toks[i + 1 + k]:
            k += 1
        acc.append(k + 1)
        steps += 1
        # commit anchor + k drafts: positions p0+i .. p0+i+k (their features came from the target)
        dr.store_context(s, torch.cat(F_[i:i + k + 1]), p0 + i)
        i += k + 1
    tot_steps += steps
    tot_tok += sum(acc)
    print(f"{prompt[:40]!r}: accept len {sum(acc) / len(acc):.2f} over {steps} steps "
          f"(dist {[acc.count(j) for j in range(1, 9)]}); target gen {N / gen_s:.1f} tok/s eager; "
          f"text {chat.decode(toks[:60])!r}", flush=True)
    st.release(s)
print(f"MEAN acceptance length {tot_tok / tot_steps:.2f}")
