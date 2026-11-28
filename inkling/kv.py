"""KV state for up to N concurrent sequences ("slots") plus the shared host KV pool.

Per visit, on the visit's GPU, every slot has:
  - conv tails [S, C, 3] (k, v, post-attention, post-FFN)
  - a ring of the last `window` K/V positions (local visits, and global visits for the near segment)
  - global visits only: a mirror of the first `gpu_ctx` positions [S, nkv, gpu_ctx, hd]
Global K/V of every position also go to the host pool (source of truth past the mirror).

Host pool: pages of `page` tokens, int8 (per token-head absmax scale) or bf16. One big pageable allocation
registered with CUDA (cudaHostRegister) so large pools are not rounded up to a power of two.
"""
import torch

BF = torch.bfloat16
F32 = torch.float32


def _register(t):
    if torch.cuda.is_available():
        err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
        return int(err) == 0
    return False


class HostKVPool:
    def __init__(self, n_visits: int, tokens: int, page: int = 4096, n_kv: int = 8, hd: int = 128,
                 dtype: str = "int8", pin: bool = True, log=print):
        self.page = page
        self.int8 = dtype == "int8"
        self.n_pages = max(1, (tokens + page - 1) // page)
        shape = (self.n_pages, n_visits, n_kv, page, hd)
        kdt = torch.int8 if self.int8 else BF
        self.K = torch.empty(shape, dtype=kdt)
        self.V = torch.empty(shape, dtype=kdt)
        if self.int8:
            self.Ks = torch.empty(shape[:-1], dtype=F32)
            self.Vs = torch.empty(shape[:-1], dtype=F32)
        else:
            self.Ks = self.Vs = torch.empty(0)
        nbytes = sum(t.numel() * t.element_size() for t in (self.K, self.V, self.Ks, self.Vs))
        pinned = pin and all(_register(t) for t in (self.K, self.V) + ((self.Ks, self.Vs) if self.int8 else ()))
        log(f"host KV pool: {self.n_pages} pages x {page} = {self.n_pages * page} tokens, {dtype}, "
            f"{nbytes / 2**30:.1f} GiB{' pinned' if pinned else ''}")
        self.free = list(range(self.n_pages))[::-1]

    @property
    def tokens(self):
        return self.n_pages * self.page

    @property
    def free_tokens(self):
        return len(self.free) * self.page

    def alloc(self) -> int:
        if not self.free:
            raise RuntimeError("host KV pool exhausted")
        return self.free.pop()

    def release(self, pages):
        self.free.extend(pages)

    # ---- data movement ---------------------------------------------------------------------------------------
    def write(self, pg, gi, off, k, v):
        """k, v [nkv, n, hd] bf16 on a GPU -> page pg, visit slot gi, offsets off..off+n."""
        n = k.shape[1]
        if self.int8:
            for x, Q, S in ((k, self.K, self.Ks), (v, self.V, self.Vs)):
                xf = x.float()
                s = xf.abs().amax(-1).clamp(min=1e-8) / 127.0
                q = torch.round(xf / s[..., None]).clamp(-127, 127).to(torch.int8)
                Q[pg, gi, :, off:off + n] = q.cpu()
                S[pg, gi, :, off:off + n] = s.cpu()
        else:
            self.K[pg, gi, :, off:off + n] = k.cpu()
            self.V[pg, gi, :, off:off + n] = v.cpu()

    def read(self, pg, gi, lo, hi, dev):
        """K, V [nkv, hi-lo, hd] bf16 on dev."""
        if self.int8:
            k = self.K[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
            v = self.V[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
            ks = self.Ks[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
            vs = self.Vs[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
            return (k.float() * ks[..., None]).to(BF), (v.float() * vs[..., None]).to(BF)
        return (self.K[pg, gi].to(dev, non_blocking=True)[:, lo:hi],
                self.V[pg, gi].to(dev, non_blocking=True)[:, lo:hi])


class State:
    def __init__(self, cfg, weights, pool: HostKVPool, n_slots: int = 4, gpu_ctx: int = 16384):
        self.cfg = cfg
        self.pool = pool
        self.n_slots = n_slots
        self.gpu_ctx = gpu_ctx
        self.pos = [0] * n_slots
        self.pages = [[] for _ in range(n_slots)]
        self.busy = [False] * n_slots
        # pinned copies read by the graph host node (C++): decode position and page table per slot
        pin = torch.cuda.is_available()
        self.pos_host = torch.zeros(n_slots, dtype=torch.long, pin_memory=pin)
        self.page_tab = torch.zeros(n_slots, max(1, pool.n_pages), dtype=torch.long, pin_memory=pin)
        self.host_bufs = {}
        self.snaps = {}          # slot -> pinned host copy of its ring + conv tails (prefix reuse)
        self.tails, self.ring, self.mirror, self.gidx, self.stage = {}, {}, {}, {}, {}
        S, H, nkv, hd, W = n_slots, cfg.hidden, cfg.n_kv, cfg.head_dim, cfg.window
        devs = sorted({weights.layers[v.layer].device for v in cfg.visits} | {weights.head_device}, key=str)
        self.pos_dev = {d: torch.zeros(S, dtype=torch.long, device=d) for d in devs}   # decode positions
        self.ring_j = {d: torch.arange(W, device=d) for d in devs}
        self.heads_ar = {d: torch.arange(nkv, device=d) for d in devs}
        self.mirror_j = {d: torch.arange(max(gpu_ctx, 1), device=d) for d in devs}
        for v in cfg.visits:
            dev = weights.layers[v.layer].device
            self.tails[v.index] = {n: torch.zeros(S, c, 3, dtype=F32, device=dev)
                                   for n, c in (("k", nkv * hd), ("v", nkv * hd), ("pa", H), ("pm", H))}
            self.ring[v.index] = (torch.zeros(S, nkv, W, hd, dtype=BF, device=dev),
                                  torch.zeros(S, nkv, W, hd, dtype=BF, device=dev))
            if v.is_global:
                self.gidx[v.index] = len(self.gidx)
                if gpu_ctx > 0:   # one spare row: decode writes past the mirror land there and are never read
                    self.mirror[v.index] = (torch.zeros(S, nkv, gpu_ctx + 1, hd, dtype=BF, device=dev),
                                            torch.zeros(S, nkv, gpu_ctx + 1, hd, dtype=BF, device=dev))
                self.stage[v.index] = (torch.zeros(S, nkv, hd, dtype=BF, device=dev),
                                       torch.zeros(S, nkv, hd, dtype=BF, device=dev))

    # ---- slot lifecycle --------------------------------------------------------------------------------------
    def acquire(self) -> int:
        for s in range(self.n_slots):
            if not self.busy[s]:
                self.busy[s] = True
                self.pos[s] = 0
                for t in self.tails.values():
                    for x in t.values():
                        x[s].zero_()
                return s
        raise RuntimeError("no free slot")

    def release(self, s: int):
        self.pool.release(self.pages[s])
        self.pages[s] = []
        self.busy[s] = False
        self.pos[s] = 0

    def reserve(self, s: int, n_tokens: int):
        need = (n_tokens + self.pool.page - 1) // self.pool.page
        while len(self.pages[s]) < need:
            pg = self.pool.alloc()
            self.page_tab[s, len(self.pages[s])] = pg
            self.pages[s].append(pg)

    # ---- global KV -------------------------------------------------------------------------------------------
    def mirror_len(self, s, vi, upto):
        return min(upto, self.gpu_ctx) if vi in self.mirror else 0

    def write_global(self, s: int, vi: int, pos0: int, k: torch.Tensor, v: torch.Tensor):
        """k, v [nkv, T, hd] bf16 on the visit's GPU, positions pos0.."""
        T = k.shape[1]
        if vi in self.mirror and pos0 < self.gpu_ctx:
            n = min(T, self.gpu_ctx - pos0)
            Kg, Vg = self.mirror[vi]
            Kg[s, :, pos0:pos0 + n] = k[:, :n]
            Vg[s, :, pos0:pos0 + n] = v[:, :n]
        gi, t = self.gidx[vi], 0
        for pg, lo, hi in self.host_range_pages(s, pos0, pos0 + T):
            self.pool.write(pg, gi, lo, k[:, t:t + hi - lo], v[:, t:t + hi - lo])
            t += hi - lo

    def write_ring(self, s, vi, pos0, k, v):
        W = self.cfg.window
        T = k.shape[1]
        n = min(T, W)
        idx = torch.arange(pos0 + T - n, pos0 + T, device=k.device) % W
        Kr, Vr = self.ring[vi]
        Kr[s][:, idx] = k[:, T - n:]
        Vr[s][:, idx] = v[:, T - n:]

    def read_ring(self, s, vi, a, b):
        """positions [a, b) (all within the last `window`) -> [nkv, b-a, hd] each."""
        Kr, Vr = self.ring[vi]
        idx = torch.arange(a, b, device=Kr.device) % self.cfg.window
        return Kr[s][:, idx], Vr[s][:, idx]

    def set_decode_positions(self, slots):
        """Copy the slots' current positions to every device (before a decode step)."""
        cpu = torch.tensor(self.pos, dtype=torch.long)
        for t in self.pos_dev.values():
            t.copy_(cpu, non_blocking=False)

    def flush_stage(self, slots):
        """After a decode step: move each slot's staged global K/V (one position) into the host pool."""
        by_dev = {}
        for vi, (k, v) in self.stage.items():
            by_dev.setdefault(k.device, []).append((vi, k, v))
        for dev, items in by_dev.items():
            K = torch.stack([k for _, k, _ in items])          # [n_vis_dev, S, nkv, hd]
            V = torch.stack([v for _, _, v in items])
            if self.pool.int8:
                out = []
                for x in (K, V):
                    xf = x.float()
                    sc = xf.abs().amax(-1).clamp(min=1e-8) / 127.0
                    out += [torch.round(xf / sc[..., None]).clamp(-127, 127).to(torch.int8).cpu(), sc.cpu()]
                Kq, Ks, Vq, Vs = out
            else:
                Kq, Vq = K.cpu(), V.cpu()
            P = self.pool.page
            for s in slots:
                p = self.pos[s]
                pg, off = self.pages[s][p // P], p % P
                for i, (vi, _, _) in enumerate(items):
                    gi = self.gidx[vi]
                    self.pool.K[pg, gi, :, off] = Kq[i, s]
                    self.pool.V[pg, gi, :, off] = Vq[i, s]
                    if self.pool.int8:
                        self.pool.Ks[pg, gi, :, off] = Ks[i, s]
                        self.pool.Vs[pg, gi, :, off] = Vs[i, s]

    def reset(self, s):
        """Back to position 0 with zeroed conv tails, keeping the slot's pages. A failed prefill chunk can leave
        ring, tails and KV partly written; re-prefilling from 0 after reset is correct by construction."""
        self.pos[s] = 0
        for t in self.tails.values():
            for x in t.values():
                x[s].zero_()

    # ---- prefix reuse ----------------------------------------------------------------------------------------
    def snapshot(self, s):
        """Copy slot s's rings and conv tails to pinned host buffers. Mirror and host pages are append-only by
        position, so with these the slot can later be put back at its current position (restore). The copies are
        queued on each device's current stream (no sync): later kernels that overwrite the ring run after them."""
        if s not in self.snaps:
            pin = lambda t: torch.empty(t.shape[1:], dtype=t.dtype, pin_memory=True)  # noqa: E731
            self.snaps[s] = {vi: ([pin(t) for t in self.ring[vi]], {n: pin(x) for n, x in self.tails[vi].items()})
                             for vi in self.ring}
        for vi, (rk, tl) in self.snaps[s].items():
            for dst, src in zip(rk, self.ring[vi]):
                dst.copy_(src[s], non_blocking=True)
            for n, dst in tl.items():
                dst.copy_(self.tails[vi][n][s], non_blocking=True)

    def restore(self, s, pos):
        """Put slot s back to the state saved by snapshot(s), taken at position `pos`."""
        for vi, (rk, tl) in self.snaps[s].items():
            for src, dst in zip(rk, self.ring[vi]):
                dst[s].copy_(src, non_blocking=True)
            for n, src in tl.items():
                self.tails[vi][n][s].copy_(src, non_blocking=True)
        self.pos[s] = pos

    def host_node(self, vi, s, nkv, rep, hd, scale):
        """Pinned (q, m, l, acc) buffers + C++ context for the graph host node of (visit, slot)."""
        key = (vi, s)
        if key not in self.host_bufs:
            from .cpu_attn import ext
            b = {"q": torch.zeros(nkv, rep, hd, pin_memory=True), "m": torch.zeros(nkv, rep, pin_memory=True),
                 "l": torch.zeros(nkv, rep, pin_memory=True), "acc": torch.zeros(nkv, rep, hd, pin_memory=True)}
            p = self.pool
            b["ctx"] = ext().host_ctx(p.K, p.V, p.Ks, p.Vs, self.gidx[vi], self.gpu_ctx, self.cfg.window, scale,
                                      b["q"], b["m"], b["l"], b["acc"], self.pos_host[s:s + 1], self.page_tab[s])
            self.host_bufs[key] = b
        return self.host_bufs[key]

    def host_range_pages(self, s, a, b):
        P = self.pool.page
        p = a
        while p < b:
            j, off = divmod(p, P)
            n = min(b - p, P - off)
            yield self.pages[s][j], off, off + n
            p += n
