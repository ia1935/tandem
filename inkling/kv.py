"""Per-sequence state and the shared host KV pool for the global (full-attention) visits.

Global K/V live in a paged pool in pinned host RAM (source of truth). Each sequence may also keep a GPU
mirror of its first `gpu_ctx` positions per global visit, so short and medium contexts never touch the host.
Local (sliding-window) visits keep a 1024-position ring on their GPU.
"""
import torch

BF = torch.bfloat16
F32 = torch.float32


class HostKVPool:
    def __init__(self, n_visits: int, tokens: int, page: int = 4096, n_kv: int = 8, hd: int = 128,
                 pin: bool = True, log=print):
        self.page = page
        self.n_pages = max(1, (tokens + page - 1) // page)
        shape = (self.n_pages, n_visits, n_kv, page, hd)
        nbytes = 2 * torch.Size(shape).numel() * 2
        log(f"host KV pool: {self.n_pages} pages x {page} tokens = {self.n_pages * page} tokens, "
            f"{nbytes / 2**30:.1f} GiB {'pinned' if pin else 'pageable'}")
        self.K = torch.empty(shape, dtype=BF, pin_memory=pin)
        self.V = torch.empty(shape, dtype=BF, pin_memory=pin)
        self.free = list(range(self.n_pages))

    @property
    def tokens(self):
        return self.n_pages * self.page

    def alloc(self) -> int:
        if not self.free:
            raise RuntimeError("host KV pool exhausted")
        return self.free.pop()

    def release(self, pages):
        self.free.extend(pages)


class SeqState:
    def __init__(self, cfg, weights, pool: HostKVPool, gpu_ctx: int):
        self.cfg = cfg
        self.pool = pool
        self.pos = 0
        self.pages = []
        self.gpu_ctx = gpu_ctx
        self.local = {}
        self.tails = {}
        self.glob_gpu = {}
        self.gidx = {}
        H, nkv, hd, W = cfg.hidden, cfg.n_kv, cfg.head_dim, cfg.window
        kvc = nkv * hd
        for v in cfg.visits:
            dev = weights.layers[v.layer].device
            self.tails[v.index] = {
                "k": torch.zeros(kvc, 3, dtype=F32, device=dev),
                "v": torch.zeros(kvc, 3, dtype=F32, device=dev),
                "pa": torch.zeros(H, 3, dtype=F32, device=dev),
                "pm": torch.zeros(H, 3, dtype=F32, device=dev),
            }
            if v.is_global:
                self.gidx[v.index] = len(self.gidx)
                if gpu_ctx > 0:
                    self.glob_gpu[v.index] = (torch.empty(nkv, gpu_ctx, hd, dtype=BF, device=dev),
                                              torch.empty(nkv, gpu_ctx, hd, dtype=BF, device=dev))
            else:
                self.local[v.index] = (torch.empty(nkv, W, hd, dtype=BF, device=dev),
                                       torch.empty(nkv, W, hd, dtype=BF, device=dev))

    def reserve(self, n_tokens: int):
        """Make sure host pages exist for positions [0, n_tokens)."""
        need = (n_tokens + self.pool.page - 1) // self.pool.page
        while len(self.pages) < need:
            self.pages.append(self.pool.alloc())

    def release(self):
        self.pool.release(self.pages)
        self.pages = []

    # ---- global KV write / read -------------------------------------------------------------
    def write_global(self, vi: int, pos0: int, k: torch.Tensor, v: torch.Tensor):
        """k, v: [nkv, T, hd] bf16 on the visit's GPU for positions pos0..pos0+T-1."""
        T = k.shape[1]
        if vi in self.glob_gpu and pos0 < self.gpu_ctx:
            n = min(T, self.gpu_ctx - pos0)
            Kg, Vg = self.glob_gpu[vi]
            Kg[:, pos0:pos0 + n] = k[:, :n]
            Vg[:, pos0:pos0 + n] = v[:, :n]
        gi, P = self.gidx[vi], self.pool.page
        kc, vc = k.cpu(), v.cpu()
        t = 0
        while t < T:
            p = pos0 + t
            pg, off = self.pages[p // P], p % P
            n = min(T - t, P - off)
            self.pool.K[pg, gi, :, off:off + n] = kc[:, t:t + n]
            self.pool.V[pg, gi, :, off:off + n] = vc[:, t:t + n]
            t += n

    def host_range_pages(self, a: int, b: int):
        """Yield (page_id, lo, hi) covering sequence positions [a, b) in page-local offsets."""
        P = self.pool.page
        p = a
        while p < b:
            j, off = divmod(p, P)
            n = min(b - p, P - off)
            yield self.pages[j], off, off + n
            p += n

    def gather_global(self, vi: int, a: int, b: int, dev):
        """K, V [nkv, b-a, hd] bf16 on dev for stored positions [a, b) (GPU mirror first, host after)."""
        parts_k, parts_v = [], []
        g = min(b, self.gpu_ctx) if vi in self.glob_gpu else 0
        if a < g:
            Kg, Vg = self.glob_gpu[vi]
            parts_k.append(Kg[:, a:g])
            parts_v.append(Vg[:, a:g])
        gi = self.gidx[vi]
        for pg, lo, hi in self.host_range_pages(max(a, g), b):
            parts_k.append(self.pool.K[pg, gi, :, lo:hi].to(dev, non_blocking=True))
            parts_v.append(self.pool.V[pg, gi, :, lo:hi].to(dev, non_blocking=True))
        if not parts_k:
            return None, None
        return torch.cat(parts_k, 1), torch.cat(parts_v, 1)
