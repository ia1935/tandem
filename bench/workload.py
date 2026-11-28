"""Agent-like workload against a running server, logging VRAM from /stats (stdlib only).

  python -m bench.workload --url http://127.0.0.1:5903 [--convs 3] [--turns 8] [--big 60000]

`convs` conversations run concurrently; each turn appends ~1.5K tokens of filler + the model's answer and asks a
short question (streamed, temperature 1). Then one `big`-token prompt arrives while one conversation decodes.
Prints per-request TTFT / decode rate (client side) and torch allocated/reserved per GPU after each request.
"""
import argparse
import json
import random
import threading
import time
import urllib.request

FILL = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def stats(url):
    d = json.loads(urllib.request.urlopen(url + "/stats", timeout=10).read())
    return " | ".join(f"{g['device']} alloc {g.get('torch_alloc_gib')} res {g.get('torch_reserved_gib')} "
                      f"peak {g.get('torch_peak_gib')} used {g['used_gib']}" for g in d["gpus"])


def stream(url, messages, max_tokens, tag):
    body = {"model": "inkling-2m", "messages": messages, "max_tokens": max_tokens, "stream": True,
            "temperature": 1.0, "reasoning_effort": "low", "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, times, text, usage = time.time(), None, [], [], {}
    for line in urllib.request.urlopen(req, timeout=7200):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            delta = c.get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.time()
                first = first or now
                times.append(now)
                text.append(delta.get("content") or "")
    if first is None:
        print(f"{tag}: FAILED (no tokens) usage={usage}", flush=True)
        return ""
    dec = (len(times) - 1) / (times[-1] - first) if len(times) > 1 else 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(f"{tag}: prompt {usage.get('prompt_tokens')} cached {cached} ttft {first - t0:.2f}s "
          f"decode {dec:.1f} tok/s ({len(times)} chunks)", flush=True)
    return "".join(text)


def conv(url, k, turns, out):
    rnd = random.Random(k)
    msgs = [{"role": "system", "content": f"You are assistant #{k}."}]
    for t in range(turns):
        msgs.append({"role": "user", "content": FILL * rnd.randint(50, 90) + f"\nTurn {t}: say something short."})
        ans = stream(url, msgs, 200, f"conv{k} turn{t}")
        msgs.append({"role": "assistant", "content": ans})
        out.append(stats(url))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5903")
    ap.add_argument("--convs", type=int, default=3)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--big", type=int, default=60000)
    a = ap.parse_args()
    print("start:", stats(a.url), flush=True)
    out = []
    th = [threading.Thread(target=conv, args=(a.url, k, a.turns, out)) for k in range(a.convs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    print("after convs:", stats(a.url), flush=True)
    bg = threading.Thread(target=stream, args=(a.url, [{"role": "user", "content": "Count from 1 to 300."}],
                                               1500, "background decode"))
    bg.start()
    time.sleep(5)
    stream(a.url, [{"role": "user", "content": FILL * (a.big // 22) + "\nWhat color is the sky?"}], 100, "big")
    bg.join()
    print("end:", stats(a.url), flush=True)


if __name__ == "__main__":
    main()
