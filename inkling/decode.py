"""Decode steps for 1..N slots, run as per-device segments, optionally replayed from CUDA graphs.

The layer split puts visits on two GPUs; a decode step is a list of segments, each on one device:
  [cuda:1 layers 0-12 pass 1] [cuda:0 13-17] [cuda:1 6-12 pass 2] [cuda:0 13-17] ... [cuda:0 18-23] [cuda:1 head]
Between segments the carried activations (x, block states, pass bookkeeping) are copied across devices.
Graphs are captured per slot tuple after one eager step (which warms up cuBLAS/Triton), and only used
when no slot needs host-RAM attention (graphs cannot contain the CPU part).
"""
import collections
import os

import torch

BF = torch.bfloat16


class Carry:
    __slots__ = ("x", "B", "pre_x", "pre_B", "prev_x", "prev_bank", "n_pre")

    def __init__(self, x):
        self.x, self.B = x, []
        self.pre_x = self.pre_B = self.prev_x = self.prev_bank = None
        self.n_pre = 0

    def tensors(self):
        """Flat list of tensors in a fixed order (None skipped)."""
        out = [self.x] + list(self.B)
        for t in (self.pre_x, self.prev_x):
            if t is not None:
                out.append(t)
        for lst in (self.pre_B, self.prev_bank):
            if lst is not None:
                out.extend(lst)
        return out

    def map(self, f):
        c = Carry(f(self.x))
        c.B = [f(b) for b in self.B]
        c.pre_x = f(self.pre_x) if self.pre_x is not None else None
        c.prev_x = f(self.prev_x) if self.prev_x is not None else None
        c.pre_B = [f(b) for b in self.pre_B] if self.pre_B is not None else None
        c.prev_bank = [f(b) for b in self.prev_bank] if self.prev_bank is not None else None
        c.n_pre = self.n_pre
        return c


def plan_segments(cfg, w):
    segs = []
    for v in cfg.visits:
        dev = w.layers[v.layer].device
        if segs and segs[-1][0] == dev:
            segs[-1][1].append(v)
        else:
            segs.append((dev, [v]))
    return segs


def mirror_bucket(n_far, cap, host=False):
    """Mirror positions global attention must read this step: 0 if nothing is far yet, else the next power of
    two >= n_far (min 1024), capped at the mirror size. Few distinct values -> few graph variants per slot set."""
    if host or os.environ.get("INKLING_MIRROR_BUCKET", "1") == "0":
        return cap
    if n_far <= 0:
        return 0
    b = 1024
    while b < n_far:
        b *= 2
    return min(b, cap)


class Decoder:
    def __init__(self, model, st, graphs=False):
        self.m, self.st, self.cfg, self.w = model, st, model.cfg, model.w
        self.segs = plan_segments(self.cfg, self.w)
        self.graphs_on = graphs
        self.taps = getattr(model, "spec_taps", set())   # visit indices whose input the drafter reads
        # captured graphs, least recently used first. Each key (slot tuple, mirror bucket, host) pins ~25-45 MiB of
        # driver memory per GPU outside the torch allocator (graph exec objects), so the count is capped
        # (INKLING_GRAPH_KEYS) and the server drops old ones when a prefill chunk needs the room (free_graphs).
        self.graphs = collections.OrderedDict()
        self.max_keys = int(os.environ.get("INKLING_GRAPH_KEYS", "12"))
        self.seen = set()

    # ---- one segment ---------------------------------------------------------------------------------------
    def _run_seg(self, batch, c, i):
        cfg, w, m = self.cfg, self.w, self.m
        dev, visits = self.segs[i]
        if i == 0:
            c.x = m.norm_embed(c.x)
        from .model import depth_attn
        for v in visits:
            if v.layer == cfg.core_start:
                if v.pass_idx == 0:
                    c.pre_x, c.pre_B, c.n_pre = c.x, list(c.B), len(c.B)
                else:
                    c.prev_x, c.prev_bank = c.x, c.B[c.n_pre + 1:]
                    c.x, c.B = c.pre_x, list(c.pre_B)
            if batch.verify and v.index in self.taps:
                batch.feats[v.index] = c.x           # drafter features: AttnRes partial entering visit v
            messages = None
            if v.pass_idx > 0:
                messages = depth_attn(c.prev_bank, c.prev_x, w.msg_q_by_dev[dev][v.layer - cfg.core_start])
            nx = m.visit(self.st, batch, v, c.x, c.B, messages)
            if getattr(m, "trace", None) is not None:
                m.trace.append(nx)
            if v.is_boundary:
                c.B = c.B + [c.x]
            c.x = nx
        return c

    def _head(self, c, batch=None):
        if batch is not None and batch.verify:
            h = self.m.final_hidden(c.x, c.B)
            batch.feats[len(self.cfg.visits)] = h
            return self.m.head(None, None, h)
        return self.m.head(c.x, c.B)

    # ---- eager ------------------------------------------------------------------------------------------------
    def _eager(self, batch, x0):
        c = Carry(x0)
        for i, (dev, _) in enumerate(self.segs):
            c = c.map(lambda t: t.to(dev))
            c = self._run_seg(batch, c, i)
        c = c.map(lambda t: t.to(self.w.head_device))
        return self._head(c, batch)

    # ---- graphs -----------------------------------------------------------------------------------------------
    def _capture(self, slots, x0, verify=0):
        from .model import Batch
        batch = Batch(list(slots), [0] * len(slots), [1] * len(slots), st=self.st, decode=True, graph=True,
                      verify=verify)
        batch.feats = {}
        parts = []
        c = Carry(x0)
        for i, (dev, _) in enumerate(self.segs + [(self.w.head_device, None)]):
            cin = c.map(lambda t: torch.empty_like(t, device=dev))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.device(dev):
                # one memory pool per device shared by every captured graph: graphs never run concurrently,
                # and each graph's live outputs are held by `parts`, so the allocator never hands them out
                self._pools = getattr(self, "_pools", {})
                pool = self._pools.setdefault(dev, torch.cuda.graph_pool_handle())
                if verify and os.environ.get("INKLING_VERIFY_POOL") == "own":
                    pool = None
                with torch.cuda.graph(g, pool=pool, stream=self._capture_stream(dev)):
                    out = (self._run_seg(batch, cin.map(lambda t: t), i) if i < len(self.segs)
                           else self._head(cin, batch))
            parts.append((dev, cin, g, out))
            c = out if i < len(self.segs) else None
        # the batch lives as long as its graphs (index tensors and, for verify, the stash outputs are baked in)
        batch.pools = self._pools      # commit graphs share the decoder's pools (spec.commit)
        return parts, batch

    def _capture_stream(self, dev):
        """A side stream per device whose cuBLAS handle/workspace exist before capture (no state touched)."""
        self._streams = getattr(self, "_streams", {})
        if dev not in self._streams:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for dt in (torch.bfloat16, torch.float32):
                    a = torch.randn(64, 64, device=dev, dtype=dt)
                    (a @ a).sum()
                    torch.bmm(a[None].expand(3, -1, -1), a[None].expand(3, -1, -1))
                    torch.matmul(a.view(8, 8, 64), a.t())
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)
            self._streams[dev] = s
        return self._streams[dev]

    def _replay(self, parts, x0):
        src = Carry(x0)
        for dev, cin, g, out in parts:
            with torch.cuda.device(dev):
                for a, b in zip(cin.tensors(), src.tensors()):
                    a.copy_(b, non_blocking=True)
                g.replay()
            src = out
        return src  # logits from the head graph

    def free_graphs(self, n=1):
        """Drop the n least recently used graph keys (their driver memory is released at once)."""
        for _ in range(min(n, len(self.graphs))):
            self.graphs.popitem(last=False)
        if not self.graphs:
            # the last graph of a shared pool is gone: PyTorch drops the pool, so its handle must not be reused
            self._pools = {}
        return len(self.graphs)

    # ---- speculative verification ----------------------------------------------------------------------------
    @torch.no_grad()
    def verify(self, s, tokens):
        """T = len(tokens) consecutive tokens of slot s at st.pos[s].. (anchor + drafts) -> (logits [T, V], batch).
        The slot's state is not changed; spec.commit(batch, n) applies the first n. Needs the far segment of
        every row inside the GPU mirror (no host RAM attention)."""
        from .model import FUSE, Batch
        FUSE["on"] = True
        try:
            st, cfg, T = self.st, self.cfg, len(tokens)
            st.reserve(s, st.pos[s] + T)
            st.set_decode_positions([s])
            x0 = self.w.embed[torch.as_tensor(tokens, dtype=torch.long)].to(self.w.head_device)
            st.decode_mlen = mirror_bucket(st.pos[s] - cfg.window, st.gpu_ctx)
            key = ("verify", s, T, st.decode_mlen)
            if self.graphs_on and key in self.seen and os.environ.get("INKLING_VERIFY_GRAPH", "1") == "1":
                if key not in self.graphs:
                    while len(self.graphs) >= self.max_keys:
                        self.free_graphs(1)
                    self.graphs[key] = self._capture([s] * T, x0, verify=T)
                self.graphs.move_to_end(key)
                parts, batch = self.graphs[key]
                return self._replay(parts, x0), batch
            batch = Batch([s] * T, [0] * T, [1] * T, st=st, decode=True, verify=T)
            batch.feats = {}
            self.seen.add(key)
            return self._eager(batch, x0), batch
        finally:
            FUSE["on"] = False

    # ---- public -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, slots, tokens):
        from .model import FUSE
        FUSE["on"] = True
        try:
            return self._step(slots, tokens)
        finally:
            FUSE["on"] = False

    def _step(self, slots, tokens):
        from .model import Batch
        st, cfg = self.st, self.cfg
        for s in slots:
            st.reserve(s, st.pos[s] + 1)
        st.set_decode_positions(slots)
        x0 = self.w.embed[torch.as_tensor(tokens, dtype=torch.long)].to(self.w.head_device)
        host = any(st.pos[s] - cfg.window + 1 > st.gpu_ctx for s in slots)
        st.decode_mlen = mirror_bucket(max(st.pos[s] for s in slots) - cfg.window + 1, st.gpu_ctx, host)
        host_graph = host and os.environ.get("INKLING_HOST_GRAPH", "0") == "1"
        st.decode_host = host_graph
        st.decode_any_host = host
        for s in slots:                  # read by the graph host node at replay time
            st.pos_host[s] = st.pos[s]
        key = (tuple(slots), st.decode_mlen, host_graph)
        if self.graphs_on and (not host or host_graph) and key in self.seen:
            if key not in self.graphs:
                while len(self.graphs) >= self.max_keys:
                    self.free_graphs(1)
                self.graphs[key] = self._capture(key[0], x0)
            self.graphs.move_to_end(key)
            logits = self._replay(self.graphs[key][0], x0)
        else:
            batch = Batch(list(slots), [st.pos[s] for s in slots], [1] * len(slots), st=st, decode=True)
            logits = self._eager(batch, x0)
            self.seen.add(key)
        st.flush_stage(slots)
        for s in slots:
            st.pos[s] += 1
        return logits
