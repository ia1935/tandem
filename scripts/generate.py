"""Prefill a prompt and decode with the engine; prints timings.

  python -m scripts.generate --prompt "..." [--max-new 64] [--pool-tokens 262144] [--gpu-ctx 32768]
  python -m scripts.generate --raw-tokens 8000 ...    # synthetic long prompt for prefill/decode timing
"""
import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.tokenizer import Chat  # noqa: E402
from inkling.weights import load_weights  # noqa: E402


def sample(logits, temperature, top_p, gen):
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, -1)
    sp, si = probs.sort(descending=True)
    keep = sp.cumsum(-1) - sp < top_p
    sp = sp * keep
    return int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser("~/inkling/ckpt"))
    ap.add_argument("--prompt", default="Explain in two sentences why the sky is blue.")
    ap.add_argument("--effort", default="none")
    ap.add_argument("--raw-tokens", type=int, default=0)
    ap.add_argument("--needle", type=int, default=0, help="passkey retrieval test with ~N tokens of filler")
    ap.add_argument("--needle-at", type=float, default=0.1, help="where the passkey sits (fraction of filler)")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--pool-tokens", type=int, default=262144)
    ap.add_argument("--gpu-ctx", type=int, default=16384)
    ap.add_argument("--kv", default="int8", choices=["int8", "bf16"])
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--devs", default="1,0", help="CUDA ids: first holds layers < split + head")
    ap.add_argument("--split", type=int, default=13)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    devs = [torch.device(f"cuda:{i}") for i in a.devs.split(",")]
    cfg = load_config(a.ckpt)
    chat = Chat(a.ckpt)
    w = load_weights(a.ckpt, cfg, devs, a.split)
    pool = HostKVPool(sum(v.is_global for v in cfg.visits), a.pool_tokens, dtype=a.kv)
    model = Model(cfg, w)
    model.enable_graphs = a.graphs
    st = State(cfg, w, pool, n_slots=a.slots, gpu_ctx=a.gpu_ctx)
    slot = st.acquire()

    if a.needle:
        filler = ("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ")
        n_rep = max(1, a.needle // len(chat.encode(filler)))
        at = int(n_rep * a.needle_at)
        key = 58312
        body = filler * at + f"The secret passkey is {key}. Remember it. " + filler * (n_rep - at)
        text = chat.render([{"role": "user", "content": body + "\nWhat is the secret passkey? Reply with the number only."}],
                           reasoning_effort=a.effort)
        ids = chat.encode(text)
        print(f"needle: passkey {key} at {a.needle_at:.0%} of filler")
    elif a.raw_tokens:
        base = chat.encode(open(__file__).read())
        ids = (base * (a.raw_tokens // len(base) + 1))[: a.raw_tokens]
        text = chat.render([{"role": "user", "content": "Summarize the code above in one line."}],
                           reasoning_effort=a.effort)
        ids = ids + chat.encode(text)
    else:
        text = chat.render([{"role": "user", "content": a.prompt}], reasoning_effort=a.effort)
        ids = chat.encode(text)
    print(f"prompt tokens: {len(ids)}")

    ids_t = torch.tensor(ids, dtype=torch.long)
    for d in devs:
        torch.cuda.synchronize(d)
    t0 = time.time()
    logits = None
    for s in range(0, len(ids), a.chunk):
        c0 = time.time()
        logits = model.prefill(st, slot, ids_t[s:s + a.chunk])
        for d in devs:
            torch.cuda.synchronize(d)
        n = min(a.chunk, len(ids) - s)
        print(f"  prefill chunk @{s}: {n} tok in {time.time() - c0:.2f}s ({n / (time.time() - c0):.0f} tok/s)")
    t_pre = time.time() - t0
    print(f"prefill: {len(ids)} tok in {t_pre:.2f}s = {len(ids) / t_pre:.1f} tok/s")

    gen = torch.Generator().manual_seed(0)
    out = []
    t1 = time.time()
    nxt = sample(logits[-1].cpu(), a.temperature, a.top_p, gen)
    for i in range(a.max_new):
        out.append(nxt)
        if nxt in chat.end_ids:
            break
        logits = model.decode(st, [slot], [nxt])
        nxt = sample(logits[-1].cpu(), a.temperature, a.top_p, gen)
    for d in devs:
        torch.cuda.synchronize(d)
    t_dec = time.time() - t1
    print(f"decode: {len(out)} tok in {t_dec:.2f}s = {len(out) / t_dec:.2f} tok/s  (context {st.pos[slot]})")
    print("---- output ----")
    print(chat.decode(out))
    for d in devs:
        print(f"{d}: peak {torch.cuda.max_memory_allocated(d) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
