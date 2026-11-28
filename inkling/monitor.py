"""Request tracking and logging; /stats JSON for the web UI (inkling/ui/index.html, served at GET /).

Log lines go to stdout (llama-swap shows them in its Logs view) and to an in-memory tail for the page.
All times are wall clock. Per request: queue wait = submit -> slot, prefill rate = prompt / (slot -> first
token), decode rate = (generated - 1) / (first token -> done). Aggregate rates use a sliding 5 s window.
"""
import collections
import threading
import time

import torch

WINDOW = 5.0


class Monitor:
    def __init__(self, log_lines=400, history=200):
        self.lock = threading.Lock()
        self.logs = collections.deque(maxlen=log_lines)
        self.done = collections.deque(maxlen=history)
        self.active = {}
        self.ev = collections.deque()          # (t_start, t_end, "prefill" | "decode", tokens)
        self.t_start = time.time()
        self.totals = {"requests": 0, "prompt_tokens": 0, "generated_tokens": 0, "errors": 0}
        self._last_tick = 0.0

    # ---- logging --------------------------------------------------------------------------------------------
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)

    @staticmethod
    def vram(devs):
        """One-line VRAM state per device: torch allocated / reserved, driver free (GiB)."""
        out = []
        for d in devs:
            free, _ = torch.cuda.mem_get_info(d)
            out.append(f"{d} alloc {torch.cuda.memory_allocated(d) / 2**30:.2f} res "
                       f"{torch.cuda.memory_reserved(d) / 2**30:.2f} free {free / 2**30:.2f}")
        return " | ".join(out)

    # ---- request lifecycle (called by the engine) --------------------------------------------------------------
    def queued(self, r):
        with self.lock:
            self.active[r.rid] = r
            self.totals["requests"] += 1
        self.log(f"[{r.rid}] queued  from={r.client} prompt={len(r.ids)} max_tokens={r.max_tokens} "
                 f"stream={r.stream} temp={r.temperature}")

    def admitted(self, r):
        r.t_admit = time.time()
        self.log(f"[{r.rid}] slot {r.slot} (waited {r.t_admit - r.t0:.2f}s)")

    def prefill_chunk(self, n, t0=None):
        self._event("prefill", n, t0)

    def prefill_done(self, r):
        dt = max(1e-6, time.time() - (r.t_admit or r.t0))
        r.prefill_tps = len(r.ids) / dt
        self.log(f"[{r.rid}] prefill {len(r.ids)} tok in {dt:.2f}s = {r.prefill_tps:.0f} tok/s")

    def decode_step(self, n, t0=None):
        self._event("decode", n, t0)

    def finished(self, r, reason):
        now = time.time()
        r.t_done = now
        gen = max(0, r.generated - 1)
        dd = now - (r.t_first or now)
        r.decode_tps = gen / dd if gen and dd > 0 else 0.0
        with self.lock:
            self.active.pop(r.rid, None)
            self.done.appendleft(self._row(r, reason))
            self.totals["prompt_tokens"] += len(r.ids)
            self.totals["generated_tokens"] += r.generated
        ttft = (r.t_first - r.t0) if r.t_first else float("nan")
        self.log(f"[{r.rid}] done    {reason}: gen={r.generated} decode={r.decode_tps:.1f} tok/s "
                 f"ttft={ttft:.2f}s total={now - r.t0:.2f}s")

    def error(self, rid, msg):
        with self.lock:
            self.totals["errors"] += 1
        self.log(f"[{rid}] error   {msg}")

    # ---- periodic summary while busy ---------------------------------------------------------------------------
    def tick(self, engine, every=10.0):
        now = time.time()
        if now - self._last_tick < every or not engine.active:
            return
        self._last_tick = now
        p, d = self.rates()
        pre = sum(1 for r in engine.active if r.done_prefill < len(r.ids))
        used = sum(engine.reserved.values()) / engine.pool.n_pages
        self.log(f"status  active={len(engine.active)} (prefill {pre}, decode {len(engine.active) - pre}) "
                 f"waiting={engine.waiting.qsize()} prefill={p:.0f} tok/s decode={d:.1f} tok/s "
                 f"pool={used:.0%} reserved")

    # ---- numbers ---------------------------------------------------------------------------------------------
    def _event(self, kind, n, t0=None):
        now = time.time()
        with self.lock:
            self.ev.append((t0 if t0 is not None else now, now, kind, n))
            while self.ev and self.ev[0][1] < now - WINDOW - 60:
                self.ev.popleft()

    def rates(self):
        """Tokens per second over the last WINDOW s, each event's tokens spread over its own duration, so a
        4 s prefill chunk counts as ~520 tok/s across those 4 s instead of a spike when it ends."""
        now = time.time()
        lo = now - WINDOW
        with self.lock:
            ev = list(self.ev)
        tot = {"prefill": 0.0, "decode": 0.0}
        for a, b, k, n in ev:
            if b < lo:
                continue
            dur = max(b - a, 1e-6)
            tot[k] += n * (min(b, now) - max(a, lo)) / dur if b > a else n
        return tot["prefill"] / WINDOW, tot["decode"] / WINDOW

    @staticmethod
    def _row(r, reason=None):
        now = time.time()
        phase = reason or ("queued" if r.slot is None else
                           "prefill" if r.done_prefill < len(r.ids) else "decode")
        gen = max(0, r.generated - 1)
        dd = (r.t_done or now) - (r.t_first or now)
        return {"id": r.rid, "client": r.client, "slot": r.slot, "phase": phase,
                "started": time.strftime("%H:%M:%S", time.localtime(r.t0)),
                "prompt": len(r.ids), "prefilled": r.done_prefill, "generated": r.generated,
                "max_tokens": r.max_tokens, "stream": r.stream,
                "queue_s": round(((r.t_admit or now) - r.t0), 2),
                "ttft_s": round(r.t_first - r.t0, 2) if r.t_first else None,
                "prefill_tps": round(r.prefill_tps, 1) if r.prefill_tps else None,
                "decode_tps": round(r.decode_tps if reason else (gen / dd if gen and dd > 0 else 0), 1),
                "elapsed_s": round((r.t_done or now) - r.t0, 2)}

    def snapshot(self, engine):
        p, d = self.rates()
        gpus = []
        for dev in engine.devs:
            free, total = torch.cuda.mem_get_info(dev)
            gpus.append({"device": str(dev), "name": torch.cuda.get_device_name(dev),
                         "used_gib": round((total - free) / 2**30, 2), "total_gib": round(total / 2**30, 2),
                         "torch_alloc_gib": round(torch.cuda.memory_allocated(dev) / 2**30, 2),
                         "torch_reserved_gib": round(torch.cuda.memory_reserved(dev) / 2**30, 2),
                         "torch_peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                         "alloc_retries": torch.cuda.memory_stats(dev).get("num_alloc_retries", 0),
                         "device_allocs": torch.cuda.memory_stats(dev).get("num_device_alloc", 0)})
        mem = {}
        try:
            for line in open("/proc/meminfo"):
                k, v = line.split(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = round(int(v.split()[0]) / 2**20, 1)
        except OSError:
            pass
        with self.lock:
            active = [self._row(r) for r in self.active.values()]
            done = list(self.done)
            logs = list(self.logs)[-150:]
            totals = dict(self.totals)
        a = engine.a
        reserved = sum(engine.reserved.values())
        return {"model": "inkling-2-mini", "uptime_s": round(time.time() - self.t_start),
                "config": {"slots": a.slots, "pool_tokens": engine.pool.tokens, "kv": a.kv, "gpu_ctx": a.gpu_ctx,
                           "chunk": a.chunk, "graphs": a.graphs, "max_model_len": a.max_model_len},
                "rates": {"prefill_tps": round(p, 1), "decode_tps": round(d, 1), "window_s": WINDOW},
                "pool": {"pages": engine.pool.n_pages, "reserved_pages": reserved, "page_tokens": engine.pool.page,
                         "free_tokens": (engine.pool.n_pages - reserved) * engine.pool.page},
                "slots_busy": sum(bool(b) for b in engine.st.busy) - len(engine.parked),
                "slots_parked": len(engine.parked), "waiting": engine.waiting.qsize(),
                "gpus": gpus, "ram_gib": mem, "totals": totals, "active": active, "recent": done, "logs": logs}

