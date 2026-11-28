"""OpenAI-compatible server over the engine: up to N concurrent streams sharing one host KV pool.

  python -m inkling.server --port 5902 [--slots 4] [--pool-tokens 2000000] [--gpu-ctx 16384] [--graphs]

Endpoints: GET / (web UI: chat + monitor), GET /stats (its JSON), GET /health, GET /v1/models,
POST /v1/chat/completions (stream or not). Request lifecycle is logged to stdout (see inkling/monitor.py).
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
from inkling.monitor import Monitor  # noqa: E402

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "index.html")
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
    n_new = n_prompt - r.cached
    return {"cache_n": r.cached, "prompt_n": n_new, "prompt_ms": round(pm, 1),
            "prompt_per_second": round(n_new / pm * 1e3, 2),
            "predicted_n": r.generated, "predicted_ms": round(gm, 1),
            "predicted_per_second": round(gen / gm * 1e3, 2) if gen else 0.0}


def usage(r, n_prompt):
    return {"prompt_tokens": n_prompt, "completion_tokens": r.generated, "total_tokens": n_prompt + r.generated,
            "prompt_tokens_details": {"cached_tokens": r.cached}}


class BadRequest(Exception):
    pass


def normalize_messages(msgs):
    """OpenAI chat messages -> what the Inkling template accepts."""
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("'messages' must be a non-empty array")
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or "role" not in m:
            raise BadRequest(f"messages[{i}] must be an object with a 'role'")
        m = dict(m)
        if m["role"] == "developer":
            m["role"] = "system"
        if m["role"] not in ("system", "user", "assistant", "tool"):
            raise BadRequest(f"messages[{i}].role '{m['role']}' is not supported")
        c = m.get("content")
        if isinstance(c, list):            # text-only part lists become one string
            if all(isinstance(p, dict) and p.get("type") in ("text", "input_text") for p in c):
                m["content"] = "".join(p.get("text", "") for p in c)
            else:
                bad = [p.get("type") for p in c if isinstance(p, dict) and p.get("type") not in ("text", "input_text")]
                raise BadRequest(f"messages[{i}]: content part types {bad} are not supported (text only)")
        elif c is not None and not isinstance(c, str):
            raise BadRequest(f"messages[{i}].content must be a string, an array of parts, or null")
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        raise BadRequest(f"messages[{i}]: tool call arguments are not valid JSON") from None
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


class StopFilter:
    """Holds back text that could be the start of a stop string; reports when one is hit."""

    def __init__(self, stops):
        self.stops = [x for x in stops if x]
        self.hold = max((len(x) for x in self.stops), default=1) - 1
        self.buf = ""
        self.hit = False

    def feed(self, text):
        if not self.stops:
            return text
        self.buf += text
        cut = min((i for i in (self.buf.find(x) for x in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            self.hit = True
            out, self.buf = self.buf[:cut], ""
            return out
        n = max(0, len(self.buf) - self.hold)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def flush(self):
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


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
        self.gen = None          # per-request torch.Generator when `seed` is given
        self.chunk_cap = 1 << 30  # lowered after a prefill OOM
        self.error = None
        self.rid = "req-" + uuid.uuid4().hex[:8]
        self.client = "-"
        self.t_admit = None
        self.t_done = None
        self.prefill_tps = None
        self.decode_tps = None
        self.gen_ids = []        # sampled tokens (the last one is never fed back)
        self.cached = 0          # prompt tokens reused from a parked slot
        self.snap = False        # slot state saved at the end of the prompt (State.snapshot)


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
        self.drafter = None
        if a.spec:      # DSpark speculative decoding for a lone decoding stream (inkling/spec.py)
            from inkling.dspark import Drafter
            self.drafter = Drafter(a.ckpt, self.cfg, self.w, devs[-1], a.slots, ctx=a.draft_ctx)
            self.model.spec_taps = set(self.drafter.taps[:-1])
            self.model.capture_at = self.model.spec_taps
        self.waiting = queue.Queue()
        self.active = []
        self.reserved = {}
        self.parked = {}         # slot -> {"live": ids its state holds, "snap": prompt ids of its snapshot, "t": time}
        self.gen = torch.Generator(device=self.w.head_device).manual_seed(0)
        self.stats = {"requests": 0, "tokens": 0}
        self.mon = Monitor()
        threading.Thread(target=self.loop, daemon=True).start()

    # ---- admission ------------------------------------------------------------------------------------------
    def _pages(self, n):
        return (n + self.pool.page - 1) // self.pool.page

    # Prefix reuse: a finished request's slot is parked with its state instead of released. A new prompt that
    # starts with what the slot holds (prompt + generated tokens) continues from there; one that starts with the
    # parked prompt (the usual multi-turn / agent case: history re-sent without the reasoning) gets the snapshot
    # taken at the end of that prompt. Parked slots are evicted LRU when a slot or pool pages are needed.
    def _match(self, ids):
        """-> (slot, position, use_snapshot) of the longest reusable parked prefix of ids, or None."""
        best = None
        for s, p in self.parked.items():
            for pre, snap in ((p["live"], False), (p["snap"], True)):
                n = len(pre) if pre else 0
                if (n >= self.a.min_reuse and n < len(ids) and (best is None or n > best[1])
                        and ids[:n] == pre):
                    best = (s, n, snap)
        return best

    def _evict(self, keep=None):
        cands = [s for s in self.parked if s != keep]
        if not cands:
            return False
        s = min(cands, key=lambda q: self.parked[q]["t"])
        del self.parked[s]
        self.st.release(s)
        return True

    def _admit(self):
        pend = []
        while not self.waiting.empty():
            pend.append(self.waiting.get())
        for r in pend:
            if r.cancelled:
                r.out.put(("done", "cancelled"))
                self.mon.finished(r, "cancelled")
                continue
            need = self._pages(len(r.ids) + r.max_tokens)
            hit = self._match(r.ids) if self.a.min_reuse > 0 else None
            keep = hit[0] if hit else None
            if keep is not None:
                need = max(need, len(self.st.pages[keep]))
            parked_pages = lambda: sum(len(self.st.pages[q]) for q in self.parked if q != keep)  # noqa: E731
            while need > self.pool.n_pages - sum(self.reserved.values()) - parked_pages() and self._evict(keep):
                pass
            if keep is None:
                while all(self.st.busy) and self._evict():
                    pass
            fits = need <= self.pool.n_pages - sum(self.reserved.values()) - parked_pages()
            if not fits or (keep is None and all(self.st.busy)):
                self.waiting.put(r)
                continue
            if keep is not None:
                s, n, snap = hit
                del self.parked[s]
                if snap:
                    self.st.restore(s, n)
                else:
                    self.st.pos[s] = n
                r.slot, r.done_prefill, r.cached = s, n, n
                self.mon.log(f"[{r.rid}] reuse   {n} of {len(r.ids)} prompt tokens from slot {s}"
                             f" ({'snapshot' if snap else 'live'})")
            else:
                r.slot = self.st.acquire()
                if self.drafter is not None:
                    self.drafter.reset(r.slot)
            self.reserved[r.slot] = need
            self.active.append(r)
            self.mon.admitted(r)

    def _finish(self, r, reason):
        if getattr(r, "spec_steps", 0):
            self.mon.log(f"[{r.rid}] spec    {r.spec_steps} steps, {r.spec_tokens / r.spec_steps:.2f} tokens/step, "
                         f"accept est {[round(a, 2) for a in r.kctl.a]}")
        s = r.slot
        self.reserved.pop(s, None)
        self.active.remove(r)
        live = r.ids[:r.done_prefill] + (r.gen_ids[:-1] if r.done_prefill == len(r.ids) else [])
        if self.st.pos[s] != len(live):     # e.g. a speculative step committed drafts past the stop token
            live = None
        if self.a.min_reuse > 0 and reason in ("stop", "length", "cancelled") and (live or r.snap):
            self.parked[s] = {"live": live, "snap": r.ids if r.snap else None, "t": time.time()}
        else:
            self.st.release(s)
        self.mon.finished(r, reason)
        r.out.put(("done", reason))

    # ---- VRAM headroom for prefill ----------------------------------------------------------------------------
    PREFILL_MIB_PER_TOKEN = 0.30     # transient peak of a prefill chunk, measured 0.27-0.29 (tests/probe_prefill_mem)
    PREFILL_MARGIN_MIB = 96

    def _fit_chunk(self, chunk):
        """Make room for a prefill chunk before running it: drop least recently used decode graphs while any GPU
        lacks the headroom, release cached blocks once, then shrink the chunk (multiples of 256) to what fits
        (an OOM restarts the prompt from 0)."""
        def room():
            # reserved-but-free memory is fragmented (an allocation that misses it retries, which is slow): count
            # a quarter of it
            out = []
            for d in self.devs:
                free, _ = torch.cuda.mem_get_info(d)
                out.append(free + 0.25 * (torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d)))
            return min(out) / 2**20 - self.PREFILL_MARGIN_MIB

        def fits(n):
            return n * self.PREFILL_MIB_PER_TOKEN <= room()
        dec = getattr(self.model, "_decoder", None)
        dropped = 0
        while not fits(chunk) and dec is not None and dec.graphs:
            dec.free_graphs(1)
            dropped += 1
        if not fits(chunk):          # cached-but-free blocks (e.g. from dropped graphs) back to the driver, once
            torch.cuda.empty_cache()
        want = chunk
        if not fits(chunk):
            chunk = max(256, min(chunk, int(room() / self.PREFILL_MIB_PER_TOKEN) // 256 * 256))
        if dropped or chunk != want:
            self.mon.log(f"vram    dropped {dropped} decode graph keys, chunk {want} -> {chunk}: "
                         f"{self.mon.vram(self.devs)}")
        return chunk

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
        sp = sp / sp.sum(-1, keepdim=True)
        if any(r.gen is not None for r in reqs):
            idx = torch.cat([torch.multinomial(sp[i:i + 1], 1, generator=r.gen or self.gen)
                             for i, r in enumerate(reqs)])
        else:
            idx = torch.multinomial(sp, 1, generator=self.gen)
        pick = si.gather(1, idx)[:, 0]
        cold = torch.tensor([r.temperature <= 0 for r in reqs], device=logits.device)
        return torch.where(cold, greedy, pick).tolist()

    def _emit(self, r, tok):
        if r.t_first is None:
            r.t_first = time.time()
        r.generated += 1
        r.last = tok
        r.gen_ids.append(tok)
        r.out.put(("tok", tok))
        if tok in self.chat.end_ids:
            return "stop"
        if r.generated >= r.max_tokens:
            return "length"
        return None

    # ---- main loop --------------------------------------------------------------------------------------------
    def loop(self):
        """Prefill and decode share the GPUs: while any stream is decoding, prefill runs in smaller chunks and
        only when decode has had its share of time (--decode-share), so a long prompt arriving does not stall
        streams that are already generating."""
        while True:
            try:
                self._loop()
            except Exception:  # noqa: BLE001 - never let the engine thread die silently
                import traceback
                self.mon.error("engine", "loop crashed:\n" + traceback.format_exc())
                for r in list(self.active):
                    r.error = "engine error"
                    self._finish(r, "error")
                torch.cuda.empty_cache()

    def _loop(self):
        share = min(max(self.a.decode_share, 0.05), 0.95)
        debt = 0.0          # decode seconds owed for prefill time spent while decoders were waiting
        while True:
            self._admit()
            if not self.active:
                time.sleep(0.005)
                continue
            for r in [r for r in self.active if r.cancelled]:
                self._finish(r, "cancelled")
            pre = [r for r in self.active if r.done_prefill < len(r.ids)]
            dec = [r for r in self.active if r.done_prefill == len(r.ids) and r.last is not None]
            if not dec:
                debt = 0.0
            if pre and (not dec or debt <= 0):
                # shortest remaining prefill first: a short prompt is not stuck behind a long one
                r = min(pre, key=lambda q: len(q.ids) - q.done_prefill)
                chunk = self._fit_chunk(min(self.a.chunk if not dec else self.a.shared_chunk, r.chunk_cap,
                                            len(r.ids) - r.done_prefill))
                a, b = r.done_prefill, min(len(r.ids), r.done_prefill + chunk)
                t_chunk = time.time()
                try:
                    feed = self.drafter is not None and b > len(r.ids) - self.drafter.ctx
                    if feed:                      # the drafter's context: features of the last positions
                        self.model.capture = {}
                    logits = self.model.prefill(self.st, r.slot, torch.tensor(r.ids[a:b], dtype=torch.long))
                    if feed:
                        cap, self.model.capture = self.model.capture, None
                        dev = self.drafter.dev
                        self.drafter.store_context(
                            r.slot, torch.stack([cap[t].to(dev) for t in self.drafter.taps], 1), a)
                except torch.OutOfMemoryError:
                    self.model.capture = None
                    # a failed chunk can leave ring/tails/KV partly written: restart this prompt from 0 with
                    # half the chunk (rare; correct by construction)
                    self.mon.log(f"[{r.rid}] OOM VRAM: {self.mon.vram(self.devs)}")
                    torch.cuda.empty_cache()
                    if r.chunk_cap <= 256 and chunk <= 256:
                        raise
                    r.chunk_cap = max(256, chunk // 2)
                    self.st.reset(r.slot)
                    r.done_prefill = r.cached = 0
                    self.mon.log(f"[{r.rid}] prefill OOM at chunk {chunk}: restarting prompt with chunk {r.chunk_cap}")
                    continue
                r.done_prefill = b
                if dec:
                    for d in self.devs:
                        torch.cuda.synchronize(d)
                    debt += (time.time() - t_chunk) * share / (1 - share)
                self.mon.prefill_chunk(b - a, t_chunk)
                if b == len(r.ids):
                    if self.a.min_reuse > 0 and len(r.ids) >= self.a.min_reuse:
                        self.st.snapshot(r.slot)
                        r.snap = True
                    self.mon.prefill_done(r)
                    reason = self._emit(r, self._sample(logits[-1:], [r])[0])
                    if reason:
                        self._finish(r, reason)
                dec = [r for r in self.active if r.done_prefill == len(r.ids) and r.last is not None]
            if dec and self._can_spec(dec, pre):
                t_dec = time.time()
                self.stats["tokens"] += self._spec_step(dec[0])
                self.mon.decode_step(1, t_dec)
                debt -= time.time() - t_dec
            elif dec:
                t_dec = time.time()
                logits = self.model.decode(self.st, [r.slot for r in dec], [r.last for r in dec])
                toks = self._sample(logits, dec)          # .tolist() syncs, so the time below is real
                for r, t in zip(dec, toks):
                    reason = self._emit(r, t)
                    if reason:
                        self._finish(r, reason)
                self.stats["tokens"] += len(dec)
                self.mon.decode_step(len(dec), t_dec)
                debt -= time.time() - t_dec
            self.mon.tick(self)

    # ---- speculative decoding (one decoding stream, nothing prefilling) ------------------------------------------
    def _can_spec(self, dec, pre):
        if self.drafter is None or len(dec) != 1 or pre:
            return False
        r = dec[0]
        # verify needs every row's far segment inside the GPU mirror (no host-RAM attention)
        return self.st.pos[r.slot] + 8 <= self.st.gpu_ctx + self.cfg.window

    def _spec_step(self, r):
        from inkling import spec
        if getattr(r, "kctl", None) is None:
            r.kctl = spec.KController(kmax=self.a.spec_kmax)
        s, p = r.slot, self.st.pos[r.slot]
        K = r.force_k.pop(0) if getattr(r, "force_k", None) else r.kctl.choose()
        K = min(K, max(0, r.max_tokens - r.generated - 1))
        drafts = self.drafter.draft(s, r.last, p, K) if K else []
        logits, b = self.model._decoder_for(self.st).verify(s, [r.last] + drafts)
        n_acc, nxt = spec.accept(logits, drafts, r.temperature, r.top_p, r.gen or self.gen)
        r.kctl.update(K, n_acc)
        n = n_acc + 1
        spec.commit(self.st, self.cfg, s, b, n, p)
        self.drafter.store_context(s, spec.feats(b, self.drafter.taps, n, self.drafter.dev), p)
        r.spec_steps = getattr(r, "spec_steps", 0) + 1
        r.spec_tokens = getattr(r, "spec_tokens", 0) + n
        emitted = 0
        for t in drafts[:n_acc] + [nxt]:
            emitted += 1
            reason = self._emit(r, t)
            if reason:
                self._finish(r, reason)
                break
        return emitted

    def submit(self, r):
        self.stats["requests"] += 1
        self.mon.queued(r)
        self.waiting.put(r)


ENGINE = None


def warmup(e, lengths=(16, 40, 300, 2048)):
    """Run tiny requests before reporting ready so torch.compile (flex, fused decode helpers) and graph capture
    happen here, not on the first user request. Two prompt lengths are needed (the second recompile marks the
    shape dynamic), then 2..slots concurrent requests compile each decode batch size."""
    t = time.time()
    tok = e.chat.encode("hi")[0]

    def run(batch):
        for r in batch:
            e.submit(r)
        for r in batch:
            while r.out.get()[0] != "done":
                pass
    for n in lengths:
        r = Request([tok] * n, 3, 0.0, 1.0, False)
        r.rid, r.client = f"warmup-{n}", "startup"
        run([r])
    if e.a.min_reuse > 0:   # a chunk past the window (far segment) and a short continuation of a parked prompt
        n = 2048 + 700
        for m in (n, n + 20):
            r = Request([tok] * m, 3, 0.0, 1.0, False)
            r.rid, r.client = f"warmup-{m}", "startup"
            run([r])
    if e.drafter is not None:  # speculative steps: draft/verify/commit graphs for every draft length
        r = Request([tok] * 300, 2 * (e.a.spec_kmax + 1) ** 2 + 8, 0.0, 1.0, False)
        r.rid, r.client = "warmup-spec", "startup"
        r.force_k = [k for k in range(e.a.spec_kmax + 1) for _ in range(3)]
        run([r])
    for k in range(2, e.a.slots + 1):       # concurrent decode: compile/capture each batch size once
        batch = [Request([tok] * 16, 8, 0.0, 1.0, False) for _ in range(k)]
        for i, r in enumerate(batch):
            r.rid, r.client = f"warmup-b{k}.{i}", "startup"
        run(batch)
    e.stats.update(requests=0, tokens=0)
    e.mon.done.clear()
    e.mon.totals.update(requests=0, prompt_tokens=0, generated_tokens=0, errors=0)
    print(f"warmup {time.time() - t:.0f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _err(self, code, msg, typ="invalid_request_error", param=None):
        if ENGINE is not None and code >= 400 and code != 404:
            ENGINE.mon.error(self.client_address[0], f"{code} {msg}")
        return self._json(code, {"error": {"message": msg, "type": typ, "param": param, "code": None}})

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, body):
        body = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "", "/index.html"):
            with open(UI, encoding="utf-8") as fh:        # read per request: UI edits need no restart
                return self._html(fh.read())
        if path == "/stats":
            return self._json(200, ENGINE.mon.snapshot(ENGINE))
        if path == "/health":
            e = ENGINE
            self._json(200, {"status": "ok", "active": len(e.active), "waiting": e.waiting.qsize(),
                             "pool_free_tokens": (e.pool.n_pages - sum(e.reserved.values())) * e.pool.page,
                             "pool_tokens": e.pool.tokens, **e.stats})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "inkling-engine",
                                                         "max_model_len": ENGINE.a.max_model_len}]})
        else:
            self._err(404, "not found", "not_found_error")

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            return self._err(404, "not found", "not_found_error")
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise BadRequest("request body must be a JSON object")
        except json.JSONDecodeError:
            return self._err(400, "request body is not valid JSON")
        except BadRequest as ex:
            return self._err(400, str(ex))
        e = ENGINE
        model_name = body.get("model") or MODEL_ID
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort", kw.get("reasoning_effort", e.a.effort))
        if kw.get("enable_thinking") is False:
            effort = "none"
        try:
            if int(body.get("n") or 1) != 1:
                raise BadRequest("only n=1 is supported")
            msgs = normalize_messages(body.get("messages"))
            tools = body.get("tools") or None
            if body.get("tool_choice") == "none":
                tools = None
            stop = body.get("stop") or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            if len(stop) > 4 or not all(isinstance(x, str) for x in stop):
                raise BadRequest("'stop' must be a string or an array of up to 4 strings", )
            temperature = float(body.get("temperature") if body.get("temperature") is not None else 1.0)
            top_p = float(body.get("top_p") if body.get("top_p") is not None else 1.0)
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or e.a.default_max_tokens)
            if max_tokens < 1:
                raise BadRequest("max_tokens must be >= 1")
        except BadRequest as ex:
            return self._err(400, str(ex))
        except (TypeError, ValueError) as ex:
            return self._err(400, f"bad parameter: {ex}")
        try:
            text = e.chat.render(msgs, reasoning_effort=effort, tools=tools)
        except Exception as ex:  # noqa: BLE001
            return self._err(400, f"template: {ex}")
        ids = e.chat.encode(text)
        limit = min(e.a.max_model_len, e.pool.tokens)
        if len(ids) + max_tokens > limit:
            max_tokens = limit - len(ids)
            if max_tokens <= 0:
                return self._err(400, f"prompt of {len(ids)} tokens exceeds context {limit}",
                                 param="messages")
        r = Request(ids, max_tokens, temperature, top_p, bool(body.get("stream")))
        r.client = self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[0].strip()
        if body.get("seed") is not None:
            r.gen = torch.Generator(device=e.w.head_device).manual_seed(int(body["seed"]))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        stopf = StopFilter(stop)
        e.submit(r)
        parser = OutputParser(e.chat)
        cid = "chatcmpl-" + r.rid[4:]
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
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "system_fingerprint": None,
                        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
            try:
                send(chunk({"role": "assistant", "content": ""}))
                n_tc = 0
                stopped = False
                while True:
                    kind, val = r.out.get()
                    if kind == "done" and val == "error":
                        send({"error": {"message": r.error or "engine error", "type": "server_error"}})
                        send("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        break
                    if kind == "done":
                        rest = stopf.flush()
                        if rest:
                            send(chunk({"content": rest}))
                        fin = "tool_calls" if parser.tool_calls else (
                            "length" if val == "length" and not stopped else "stop")
                        last = chunk({}, fin)
                        last["timings"] = timings(r, len(ids))       # llama.cpp extension (llama-swap reads it)
                        send(last)
                        if include_usage:
                            u = chunk({})
                            u["choices"] = []
                            u["usage"] = usage(r, len(ids))
                            send(u)
                        send("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                        break
                    if stopped:
                        continue
                    for field, d in parser.feed(val):
                        if field == "tool_call":
                            send(chunk({"tool_calls": [{"index": n_tc, **d}]}))
                            n_tc += 1
                        elif field == "content":
                            d = stopf.feed(d)
                            if d:
                                send(chunk({"content": d}))
                            if stopf.hit:
                                stopped = True
                                r.cancelled = True
                                break
                        else:
                            send(chunk({field: d}))
            except (BrokenPipeError, ConnectionResetError):
                r.cancelled = True
            return
        content, reasoning = [], []
        reason = "stop"
        stopped = False
        while True:
            kind, val = r.out.get()
            if kind == "done":
                reason = val
                break
            if stopped:
                continue
            for field, d in parser.feed(val):
                if field == "content":
                    content.append(stopf.feed(d))
                    if stopf.hit:
                        stopped = True
                        r.cancelled = True
                        break
                elif field == "reasoning_content":
                    reasoning.append(d)
        if reason == "error":
            return self._err(500, r.error or "engine error", "server_error")
        content.append(stopf.flush())
        msg = {"role": "assistant", "content": "".join(content) or None, "refusal": None}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if parser.tool_calls:
            msg["tool_calls"] = parser.tool_calls
        fin = "tool_calls" if parser.tool_calls else ("length" if reason == "length" and not stopped else "stop")
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model_name,
                         "system_fingerprint": None,
                         "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": fin}],
                         "usage": usage(r, len(ids)),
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
    ap.add_argument("--shared-chunk", type=int, default=512, help="prefill chunk while other streams decode")
    ap.add_argument("--decode-share", type=float, default=0.5, help="GPU time share for decode when both run")
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--default-max-tokens", type=int, default=4096)
    ap.add_argument("--devs", default="1,0")
    ap.add_argument("--split", type=int, default=13)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--spec", action=argparse.BooleanOptionalAction, default=False,
                    help="DSpark speculative decoding for a lone decoding stream")
    ap.add_argument("--spec-kmax", type=int, default=4, help="longest draft (adaptive 0..kmax per step)")
    ap.add_argument("--draft-ctx", type=int, default=1040, help="positions of context the drafter keeps per slot")
    ap.add_argument("--min-reuse", type=int, default=512,
                    help="shortest parked prefix worth reusing (and prompt length that gets a snapshot); 0 = off")
    a = ap.parse_args()
    t0 = time.time()
    ENGINE = Engine(a)
    warmup(ENGINE)
    print(f"ready in {time.time() - t0:.0f}s on {a.host}:{a.port} slots={a.slots} pool={ENGINE.pool.tokens} "
          f"gpu_ctx={a.gpu_ctx} kv={a.kv} graphs={a.graphs}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
