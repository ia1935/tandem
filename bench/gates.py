"""Acceptance gates against a running server (stdlib only).

  python -m bench.gates --url http://127.0.0.1:5902 [--ctx 32000] [--streams 4] [--only needle,soak,chat,tools]

needle: one passkey at ~50% and one at ~95% of a ~ctx-token filler, both must be found exactly.
soak:   `streams` concurrent requests, each with its own passkey at a different depth (shared pool).
chat:   short chat sanity + streaming; tools: one tool-call round trip.
"""
import argparse
import json
import random
import threading
import time
import urllib.request

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
TOK_PER_FILLER = 22  # measured with the Inkling tokenizer (scripts/generate.py --needle)


def post(url, body, timeout=7200):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def needle_doc(ctx, depths, keys):
    n = max(1, ctx // TOK_PER_FILLER)
    parts, last = [], 0
    for d, k in sorted(zip(depths, keys)):
        at = int(n * d)
        parts.append(FILLER * (at - last))
        parts.append(f"The secret passkey number {len(parts) // 2 + 1} is {k}. ")
        last = at
    parts.append(FILLER * (n - last))
    return "".join(parts)


def ask(url, doc, question, max_tokens=400):
    t = time.time()
    r = post(url, {"messages": [{"role": "user", "content": doc + "\n" + question}], "temperature": 0,
                   "max_tokens": max_tokens, "reasoning_effort": "none"})
    msg = r["choices"][0]["message"]
    return (msg.get("content") or "") + " " + (msg.get("reasoning_content") or ""), r["usage"], time.time() - t, r


def gate_needle(url, ctx):
    keys = [random.randint(10000, 99999) for _ in range(2)]
    doc = needle_doc(ctx, [0.5, 0.95], keys)
    text, usage, dt, _ = ask(url, doc, "List every secret passkey number in the text, in order. Numbers only.")
    ok = all(str(k) in text for k in keys)
    print(f"needle ctx={usage['prompt_tokens']} keys={keys} found={ok} in {dt:.0f}s")
    return ok


def gate_soak(url, ctx, streams):
    res = [None] * streams

    def one(i):
        k = random.randint(10000, 99999)
        doc = needle_doc(ctx, [0.2 + 0.6 * i / max(1, streams - 1)], [k])
        text, usage, dt, _ = ask(url, doc, "What is the secret passkey number? Number only.")
        res[i] = (str(k) in text, usage["prompt_tokens"], round(dt), k)
    th = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    t = time.time()
    for x in th:
        x.start()
        time.sleep(0.5)
    for x in th:
        x.join()
    ok = all(r[0] for r in res)
    print(f"soak {streams} streams x ~{ctx}: {res} all_found={ok} wall {time.time() - t:.0f}s")
    return ok


def gate_chat(url):
    _, usage, dt, r = ask(url, "", "Reply with exactly: hello world", 200)
    c = r["choices"][0]["message"].get("content") or ""
    ok = "hello world" in c.lower()
    print(f"chat: {c!r} ok={ok} ({dt:.1f}s, {usage})")
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps({
        "messages": [{"role": "user", "content": "Count from 1 to 5."}], "stream": True, "max_tokens": 200,
        "temperature": 0, "reasoning_effort": "none"}).encode(), headers={"Content-Type": "application/json"})
    n, text = 0, ""
    with urllib.request.urlopen(req, timeout=600) as f:
        for line in f:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])["choices"][0]["delta"]
                text += d.get("content") or ""
                n += 1
    ok2 = "5" in text
    print(f"stream: {n} chunks, content {text!r} ok={ok2}")
    return ok and ok2


def gate_tools(url):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                                "parameters": {"type": "object", "properties": {
                                                    "city": {"type": "string"}}, "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "What's the weather in Paris? Use the tool."}]
    r = post(url, {"messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 600,
                   "reasoning_effort": "none"})
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in \
        calls[0]["function"]["arguments"].lower()
    print(f"tools: {calls} ok={ok}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5902")
    ap.add_argument("--ctx", type=int, default=32000)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--only", default="chat,tools,needle,soak")
    a = ap.parse_args()
    random.seed(1)
    res = {}
    for g in a.only.split(","):
        res[g] = {"chat": lambda: gate_chat(a.url), "tools": lambda: gate_tools(a.url),
                  "needle": lambda: gate_needle(a.url, a.ctx),
                  "soak": lambda: gate_soak(a.url, a.ctx, a.streams)}[g]()
    print("GATES", json.dumps(res), "PASS" if all(res.values()) else "FAIL")


if __name__ == "__main__":
    main()
