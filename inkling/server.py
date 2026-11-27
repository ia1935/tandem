"""OpenAI-compatible server over the engine: up to N concurrent streams sharing one host KV pool.

  python -m inkling.server --port 5902 [--slots 4] [--pool-tokens 2000000] [--gpu-ctx 16384] [--graphs]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream or not).
One engine thread owns the GPUs. Each loop iteration: admit waiting requests into free slots (if the pool has
room for prompt + max_tokens), run one prefill chunk for one prefilling request, then one batched decode step
for every decoding request.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from inkling.config import load_config  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.tokenizer import Chat  # noqa: E402
from inkling.weights import load_weights  # noqa: E402

MODEL_ID = "inkling-2-mini"


class OutputParser:
    """Maps the model's message/channel tokens to OpenAI deltas."""

    def __init__(self, chat):
        t = chat.tok
        self.ids = {n: t.token_to_id(f"<|{n}|>") for n in (
            "message_model", "content_thinking", "content_text", "content_invoke_tool_json",
            "content_invoke_tool_text", "content_tool_error", "end_message", "content_model_end_sampling")}
        self.chat = chat
        self.channel = None
        self.buf = []        # undecoded ids of the current channel (for multi-byte safety)
        self.emitted = 0
        self.tool_buf = []
        self.tool_calls = []

    def _flush_text(self, final=False):
        text = self.chat.decode(self.buf)
        if not final and text.endswith("\ufffd"):
            return ""
        new = text[self.emitted:]
        self.emitted = len(text)
        return new

    def feed(self, tid):
        """-> list of (field, text) deltas; field in reasoning_content / content / tool_call."""
        ids = self.ids
        out = []
        if tid == ids["message_model"]:
            self.channel = "header"
            return out
        for name, ch in (("content_thinking", "reasoning_content"), ("content_text", "content"),
                         ("content_invoke_tool_text", "content"), ("content_tool_error", "content"),
                         ("content_invoke_tool_json", "tool")):
            if tid == ids[name]:
                self.channel, self.buf, self.emitted = ch, [], 0
                return out
        if tid in (ids["end_message"], ids["content_model_end_sampling"]):
            if self.channel in ("reasoning_content", "content"):
                rest = self._flush_text(final=True)
                if rest:
                    out.append((self.channel, rest))
            elif self.channel == "tool":
                raw = self.chat.decode(self.buf)
                try:
                    obj = json.loads(raw)
                    call = {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                            "function": {"name": obj.get("name", ""),
                                         "arguments": json.dumps(obj.get("args", obj.get("arguments", {})))}}
                    self.tool_calls.append(call)
                    out.append(("tool_call", call))
                except (json.JSONDecodeError, AttributeError):
                    out.append(("content", raw))
            self.channel, self.buf, self.emitted = None, [], 0
            return out
        if self.channel in ("reasoning_content", "content"):
            self.buf.append(tid)
            d = self._flush_text()
            if d:
                out.append((self.channel, d))
        elif self.channel == "tool":
            self.buf.append(tid)
        return out


def timings(r, n_prompt):
    """llama.cpp-style timings (read by llama-swap's Activity view). Prompt phase = submit -> first token."""
    now = time.time()
    tf = r.t_first or now
    pm, gm = max(1e-6, (tf - r.t0) * 1e3), max(1e-6, (now - tf) * 1e3)
    gen = max(0, r.generated - 1)            # first token is produced by the prefill step
    return {"cache_n": 0, "prompt_n": n_prompt, "prompt_ms": round(pm, 1),
            "prompt_per_second": round(n_prompt / pm * 1e3, 2),
            "predicted_n": r.generated, "predicted_ms": round(gm, 1),
            "predicted_per_second": round(gen / gm * 1e3, 2) if gen else 0.0}


class Request:
    def __init__(self, ids, max_tokens, temperature, top_p, stream):
        self.ids = ids
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.stream = stream
        self.out = queue.Queue()
        self.cancelled = False
        self.slot = None
        self.done_prefill = 0
        self.generated = 0
        self.last = None
        self.t0 = time.time()
        self.t_first = None


class Engine:
    def __init__(self, a):
        torch.set_num_threads(a.threads)
        self.a = a
        devs = [torch.device(f"cuda:{i}") for i in a.devs.split(",")]
        self.devs = devs
        self.cfg = load_config(a.ckpt)
        self.chat = Chat(a.ckpt)
        self.w = load_weights(a.ckpt, self.cfg, devs, a.split, log=lambda *_: None)
        self.pool = HostKVPool(sum(v.is_global for v in self.cfg.visits), a.pool_tokens, dtype=a.kv)
        self.model = Model(self.cfg, self.w)
        self.model.enable_graphs = a.graphs
        self.st = State(self.cfg, self.w, self.pool, n_slots=a.slots, gpu_ctx=a.gpu_ctx)
        self.waiting = queue.Queue()
        self.active = []
        self.reserved = {}
        self.gen = torch.Generator(device=self.w.head_device).manual_seed(0)
        self.stats = {"requests": 0, "tokens": 0}
        threading.Thread(target=self.loop, daemon=True).start()

    # ---- admission ------------------------------------------------------------------------------------------
    def _pages(self, n):
        return (n + self.pool.page - 1) // self.pool.page

    def _admit(self):
        pend = []
        while not self.waiting.empty():
            pend.append(self.waiting.get())
        for r in pend:
            need = self._pages(len(r.ids) + r.max_tokens)
            free = self.pool.n_pages - sum(self.reserved.values())
            if r.cancelled:
                r.out.put(("done", "cancelled"))
                continue
            if any(not b for b in self.st.busy) and need <= free:
                r.slot = self.st.acquire()
                self.reserved[r.slot] = need
                self.active.append(r)
            else:
                self.waiting.put(r)

    def _finish(self, r, reason):
        self.st.release(r.slot)
        self.reserved.pop(r.slot, None)
        self.active.remove(r)
        r.out.put(("done", reason))

    # ---- sampling on the GPU --------------------------------------------------------------------------------
    def _sample(self, logits, reqs):
        temps = torch.tensor([max(r.temperature, 1e-5) for r in reqs], device=logits.device)[:, None]
        greedy = logits.argmax(-1)
        if all(r.temperature <= 0 for r in reqs):
            return greedy.tolist()
        probs = torch.softmax(logits / temps, -1)
        sp, si = probs.sort(-1, descending=True)
        top_p = torch.tensor([r.top_p for r in reqs], device=logits.device)[:, None]
        sp = sp * ((sp.cumsum(-1) - sp) < top_p)
        pick = si.gather(1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=self.gen))[:, 0]
        cold = torch.tensor([r.temperature <= 0 for r in reqs], device=logits.device)
        return torch.where(cold, greedy, pick).tolist()

    def _emit(self, r, tok):
        if r.t_first is None:
            r.t_first = time.time()
        r.generated += 1
        r.last = tok
        r.out.put(("tok", tok))
        if tok in self.chat.end_ids:
            return "stop"
        if r.generated >= r.max_tokens:
            return "length"
        return None

    # ---- main loop --------------------------------------------------------------------------------------------
    def loop(self):
        while True:
            self._admit()
            if not self.active:
                time.sleep(0.005)
                continue
            for r in [r for r in self.active if r.cancelled]:
                self._finish(r, "cancelled")
            pre = [r for r in self.active if r.done_prefill < len(r.ids)]
            if pre:
                r = pre[0]
                a, b = r.done_prefill, min(len(r.ids), r.done_prefill + self.a.chunk)
                logits = self.model.prefill(self.st, r.slot, torch.tensor(r.ids[a:b], dtype=torch.long))
                r.done_prefill = b
                if b == len(r.ids):
                    reason = self._emit(r, self._sample(logits[-1:], [r])[0])
                    if reason:
                        self._finish(r, reason)
            dec = [r for r in self.active if r.done_prefill == len(r.ids) and r.last is not None]
            if dec:
                logits = self.model.decode(self.st, [r.slot for r in dec], [r.last for r in dec])
                toks = self._sample(logits, dec)
                for r, t in zip(dec, toks):
                    reason = self._emit(r, t)
                    if reason:
                        self._finish(r, reason)
                self.stats["tokens"] += len(dec)

    def submit(self, r):
        self.stats["requests"] += 1
        self.waiting.put(r)


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            e = ENGINE
            self._json(200, {"status": "ok", "active": len(e.active), "waiting": e.waiting.qsize(),
                             "pool_free_tokens": (e.pool.n_pages - sum(e.reserved.values())) * e.pool.page,
                             "pool_tokens": e.pool.tokens, **e.stats})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                                                         "max_model_len": ENGINE.a.max_model_len}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n))
        except json.JSONDecodeError:
            return self._json(400, {"error": "bad json"})
        e = ENGINE
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort", kw.get("reasoning_effort", e.a.effort))
        if kw.get("enable_thinking") is False:
            effort = "none"
        try:
            text = e.chat.render(body.get("messages", []), reasoning_effort=effort, tools=body.get("tools"))
        except Exception as ex:  # noqa: BLE001
            return self._json(400, {"error": f"template: {ex}"})
        ids = e.chat.encode(text)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or e.a.default_max_tokens)
        limit = min(e.a.max_model_len, e.pool.tokens)
        if len(ids) + max_tokens > limit:
            max_tokens = limit - len(ids)
            if max_tokens <= 0:
                return self._json(400, {"error": f"prompt of {len(ids)} tokens exceeds context {limit}"})
        r = Request(ids, max_tokens, float(body.get("temperature", 1.0)), float(body.get("top_p", 1.0)),
                    bool(body.get("stream")))
        e.submit(r)
        parser = OutputParser(e.chat)
        cid = "chatcmpl-" + uuid.uuid4().hex[:16]
        created = int(time.time())
        if r.stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(obj):
                data = f"data: {json.dumps(obj) if not isinstance(obj, str) else obj}\n\n".encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            try:
                send(chunk({"role": "assistant"}))
                n_tc = 0
                while True:
                    kind, val = r.out.get()
                    if kind == "done":
                        fin = "tool_calls" if parser.tool_calls else ("length" if val == "length" else "stop")
                        last = chunk({}, fin)
                        last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": r.generated,
                                         "total_tokens": len(ids) + r.generated}
                        last["timings"] = timings(r, len(ids))
                        send(last)
                        send("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        break
                    for field, d in parser.feed(val):
                        if field == "tool_call":
                            send(chunk({"tool_calls": [{"index": n_tc, **d}]}))
                            n_tc += 1
                        else:
                            send(chunk({field: d}))
            except (BrokenPipeError, ConnectionResetError):
                r.cancelled = True
            return
        content, reasoning = [], []
        reason = "stop"
        while True:
            kind, val = r.out.get()
            if kind == "done":
                reason = val
                break
            for field, d in parser.feed(val):
                if field == "content":
                    content.append(d)
                elif field == "reasoning_content":
                    reasoning.append(d)
        msg = {"role": "assistant", "content": "".join(content) or None}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if parser.tool_calls:
            msg["tool_calls"] = parser.tool_calls
        fin = "tool_calls" if parser.tool_calls else ("length" if reason == "length" else "stop")
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                         "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": r.generated,
                                   "total_tokens": len(ids) + r.generated},
                         "timings": timings(r, len(ids))})


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser("~/inkling/ckpt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5902)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--pool-tokens", type=int, default=1_048_576)
    ap.add_argument("--max-model-len", type=int, default=1_048_576)
    ap.add_argument("--gpu-ctx", type=int, default=16384)
    ap.add_argument("--kv", default="int8", choices=["int8", "bf16"])
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--default-max-tokens", type=int, default=4096)
    ap.add_argument("--devs", default="1,0")
    ap.add_argument("--split", type=int, default=13)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    ENGINE = Engine(a)
    print(f"ready in {time.time() - t0:.0f}s on {a.host}:{a.port} slots={a.slots} pool={ENGINE.pool.tokens} "
          f"gpu_ctx={a.gpu_ctx} kv={a.kv} graphs={a.graphs}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
