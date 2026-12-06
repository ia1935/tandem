"""In-process benchmark for the engine (one config per run, one JSON line appended to bench/ledger.jsonl).

  python -m bench.bench --config bench/configs/<name>.json [--label x]

Config keys (all optional): gpu_ctx, chunk, kv ("int8"|"bf16"), pool_tokens, slots, graphs (bool),
metrics (list of: c1, c2, c4, prefill2k, prefill16k, longdecode), env (dict of env vars), samples.
Refuses to run if llama-swap has a model loaded or another process is on the GPUs.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))


def preflight():
    try:
        swap = os.environ.get("INKLING_SWAP_URL", "http://127.0.0.1:8080")
        running = json.loads(urllib.request.urlopen(f"{swap}/running", timeout=5).read())
        if running.get("running"):
            sys.exit(f"refusing: llama-swap has a model loaded: {running}")
    except OSError as e:
        print(f"warning: llama-swap not reachable ({e})")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split()
    if apps:
        sys.exit(f"refusing: GPU processes running: {apps}")
    mem = dict(line.split(":") for line in open("/proc/meminfo").read().splitlines())
    return {"mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    cfgj = json.load(open(a.config))
    for k, v in cfgj.get("env", {}).items():
        os.environ[k] = str(v)
    pre = preflight()

    import torch
    from inkling.config import load_config
    from inkling.kv import HostKVPool, State
    from inkling.model import Model
    from inkling.tokenizer import Chat
    from inkling.weights import load_weights

    ck = os.path.expanduser("~/inkling/ckpt")
    torch.set_num_threads(6)
    devs = [torch.device("cuda:1"), torch.device("cuda:0")]
    t0 = time.time()
    cfg = load_config(ck)
    w = load_weights(ck, cfg, devs, 13, log=lambda *_: None)
    chat = Chat(ck)
    slots_n = cfgj.get("slots", 4)
    pool = HostKVPool(sum(v.is_global for v in cfg.visits), cfgj.get("pool_tokens", 262144),
                      dtype=cfgj.get("kv", "int8"), log=lambda *_: None)
    model = Model(cfg, w)
    if cfgj.get("graphs"):
        model.enable_graphs = True
    st = State(cfg, w, pool, n_slots=slots_n, gpu_ctx=cfgj.get("gpu_ctx", 16384))
    load_s = time.time() - t0
    sync = lambda: [torch.cuda.synchronize(d) for d in devs]  # noqa: E731
    text = open(os.path.join(HERE, "..", "inkling", "model.py")).read() * 40
    corpus = chat.encode(text)
    chunk = cfgj.get("chunk", 2048)
    samples = cfgj.get("samples", 6)
    res = {"config": os.path.basename(a.config), "label": a.label, "load_s": round(load_s, 1), **pre}

    def prompt(n, off):
        return torch.tensor(corpus[off:off + n], dtype=torch.long)

    def prefill(s, ids):
        lg = None
        for c in range(0, ids.shape[0], chunk):
            lg = model.prefill(st, s, ids[c:c + chunk])
        return lg

    def decode_round(N, ctx, n_new, off):
        slots = [st.acquire() for _ in range(N)]
        toks = []
        for i, s in enumerate(slots):
            lg = prefill(s, prompt(ctx, off + 997 * i))
            toks.append(int(lg[-1].argmax()))
        sync()
        t = time.perf_counter()
        for _ in range(n_new):
            lg = model.decode(st, slots, toks)
            toks = lg.argmax(-1).tolist()
        sync()
        dt = time.perf_counter() - t
        for s in slots:
            st.release(s)
        return N * n_new / dt

    metrics = cfgj.get("metrics", ["c1", "c2", "c4", "prefill2k"])
    decode_round(1, 64, 4, 0)  # warm-up (Triton JIT, C++ ext, graphs)
    for m in metrics:
        if m in ("c1", "c2", "c4"):
            N = int(m[1])
            if N > slots_n:
                continue
            xs = [decode_round(N, 300, 48, 5000 * k) for k in range(samples)]
            res[m] = round(statistics.median(xs), 2)
            res[m + "_all"] = [round(x, 2) for x in xs]
        elif m.startswith("prefill"):
            n = int(m[len("prefill"):-1]) * 1024
            xs = []
            for k in range(2):
                s = st.acquire()
                ids = prompt(n, 20000 + 3000 * k)
                sync()
                t = time.perf_counter()
                prefill(s, ids)
                sync()
                xs.append(n / (time.perf_counter() - t))
                st.release(s)
            res[m] = round(statistics.median(xs), 1)
        elif m.startswith("longdecode"):
            n = int(m[len("longdecode"):-1]) * 1024 if m != "longdecode" else 65536
            s = st.acquire()
            t = time.perf_counter()
            lg = prefill(s, prompt(n, 0))
            sync()
            res[m + "_prefill"] = round(n / (time.perf_counter() - t), 1)
            tok = int(lg[-1].argmax())
            for _ in range(4):        # first steps capture graphs for the new (slots, mirror bucket) key
                tok = int(model.decode(st, [s], [tok])[0].argmax())
            sync()
            t = time.perf_counter()
            for _ in range(32):
                tok = int(model.decode(st, [s], [tok])[0].argmax())
            sync()
            res[m] = round(32 / (time.perf_counter() - t), 2)
            st.release(s)
    res["peak_gib"] = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in devs]
    dep = os.path.join(HERE, "..", ".deployed")
    res["git"] = open(dep).read().strip() if os.path.exists(dep) else "unknown"
    res["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    line = json.dumps(res)
    print(line)
    os.makedirs(os.path.expanduser("~/inkling/runs"), exist_ok=True)
    with open(os.path.expanduser("~/inkling/runs/ledger.jsonl"), "a") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main()
