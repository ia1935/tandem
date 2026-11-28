"""Speculative decoding with the DSpark drafter (one decoding slot): draft -> verify -> commit.

A step: the drafter proposes K tokens after the anchor (the last sampled, not yet processed token); the target
runs anchor + drafts as one verify batch (Decoder.verify, nothing written); the longest prefix the target agrees
with is accepted, plus one token sampled by the target after it (the next anchor). commit() then writes the
anchor + accepted drafts (n positions) into the slot: ring, mirror, host pool and conv tails; the drafter stores
their features as context.

Sampling (temperature > 0) stays exact: with a deterministic (greedy) draft, draft token x is accepted with
probability p(x) under the target's distribution; on rejection the next token is sampled from p with x removed.
"""
import os

import torch


def commit(st, cfg, s, batch, n, p0):
    """Write the first n verified tokens (positions p0..p0+n-1) of slot s from the verify batch's stashes:
    rings, mirror and conv tails on the GPUs (CUDA graphs per device and n when the verify step was a graph
    replay), then the host pool (one quantize + copy per device)."""
    if batch.graph and os.environ.get("INKLING_COMMIT_GRAPH", "1") == "1":
        gs = batch.__dict__.setdefault("commit_graphs", {})
        if n not in gs:
            gs[n] = _capture_commit(st, cfg, s, batch, n, getattr(batch, "pools", None))
        for dev, g in gs[n]:
            with torch.cuda.device(dev):
                g.replay()
    else:
        for dev in _devices(batch):
            _gpu_commit(st, cfg, s, batch, n, dev)
    _host_commit(st, s, batch, n, p0)
    st.pos[s] = p0 + n


def _devices(batch):
    return sorted({k.device for k, _ in batch.kv_stash.values()} | {c.device for _, _, c in batch.tail_stash}, key=str)


def _capture_commit(st, cfg, s, batch, n, pools=None):
    out = []
    for dev in _devices(batch):
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        g = torch.cuda.CUDAGraph()
        pool = pools.get(dev) if pools else None
        with torch.cuda.device(dev), torch.cuda.graph(g, stream=stream, pool=pool):
            _gpu_commit(st, cfg, s, batch, n, dev)
        out.append((dev, g))
    return out


def _gpu_commit(st, cfg, s, batch, n, dev):
    for tails, slot, ctx in batch.tail_stash:
        if ctx.device == dev:
            tails[slot].copy_(ctx[:, n:n + 3])
    pos = st.pos_dev[dev][s] + torch.arange(n, device=dev)
    rj, wj = pos % cfg.window, torch.clamp(pos, max=st.gpu_ctx)
    for vi, (k, v) in batch.kv_stash.items():           # k, v [T, nkv, hd] on the visit's GPU
        if k.device != dev:
            continue
        Kr, Vr = st.ring[vi]
        Kr[s][:, rj] = k[:n].transpose(0, 1)
        Vr[s][:, rj] = v[:n].transpose(0, 1)
        if vi in st.mirror:
            Km, Vm = st.mirror[vi]
            Km[s][:, wj] = k[:n].transpose(0, 1)
            Vm[s][:, wj] = v[:n].transpose(0, 1)


def _host_commit(st, s, batch, n, p0):
    pool = st.pool
    by_dev = {}
    for vi, (k, v) in batch.kv_stash.items():
        if vi in st.gidx:
            by_dev.setdefault(k.device, []).append((st.gidx[vi], k, v))
    ranges = list(st.host_range_pages(s, p0, p0 + n))
    for items in by_dev.values():
        K = torch.stack([k[:n] for _, k, _ in items])    # [g, n, nkv, hd]
        V = torch.stack([v[:n] for _, _, v in items])
        if pool.int8:
            out = []
            for x in (K, V):
                xf = x.float()
                sc = xf.abs().amax(-1).clamp(min=1e-8) / 127.0
                out += [torch.round(xf / sc[..., None]).clamp(-127, 127).to(torch.int8).cpu(), sc.cpu()]
            Kq, Ks, Vq, Vs = out
        else:
            Kq, Vq = K.cpu(), V.cpu()
        for i, (gi, _, _) in enumerate(items):
            t = 0
            for pg, lo, hi in ranges:
                m = hi - lo
                pool.K[pg, gi, :, lo:hi] = Kq[i, t:t + m].transpose(0, 1)
                pool.V[pg, gi, :, lo:hi] = Vq[i, t:t + m].transpose(0, 1)
                if pool.int8:
                    pool.Ks[pg, gi, :, lo:hi] = Ks[i, t:t + m].transpose(0, 1)
                    pool.Vs[pg, gi, :, lo:hi] = Vs[i, t:t + m].transpose(0, 1)
                t += m


def feats(batch, taps, n, dev):
    """[n, taps, H] drafter features of the first n verified rows, on dev."""
    return torch.stack([batch.feats[t][:n].to(dev) for t in taps], 1)


def accept(logits, drafts, temperature=0.0, top_p=1.0, gen=None):
    """logits [K+1, V] of anchor + K drafts. -> (n_accepted_drafts, next_token)."""
    K = len(drafts)
    if temperature <= 0:
        tgt = logits.argmax(-1).tolist()
        n = 0
        while n < K and tgt[n] == drafts[n]:
            n += 1
        return n, tgt[n]
    probs = torch.softmax(logits.float() / temperature, -1)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        probs = torch.zeros_like(probs).scatter_(-1, si, sp * keep)
        probs = probs / probs.sum(-1, keepdim=True)
    if K == 0:
        return 0, int(torch.multinomial(probs[0], 1, generator=gen))
    d = torch.tensor(drafts, dtype=torch.long, device=logits.device)
    pd = probs[torch.arange(K, device=logits.device), d]
    u = torch.rand(K, device=logits.device, generator=gen)
    ok = (u < pd).tolist()
    n = 0
    while n < K and ok[n]:
        n += 1
    row = probs[n]
    if n < K:                                   # rejected draft: sample from p without it
        row = row.clone()
        row[drafts[n]] = 0
        row = row / row.sum()
    return n, int(torch.multinomial(row, 1, generator=gen))


class KController:
    """Draft length per step from online acceptance estimates. a[j]: P(draft j+1 accepted | drafts <= j
    accepted), EMA over this request's steps. Step cost (ms) measured on the PC (tests/test_spec, 2026-11-28):
    verify 29.0 + 6.1 per draft, drafting 5.5 + 0.4 per draft. K = 0 still verifies the anchor alone, so the
    drafter keeps its context; every `probe` steps at K = 0 one K = 1 step refreshes the estimates."""
    COST = (29.0, 6.1, 5.5, 0.4)

    def __init__(self, kmax=4, prior=(0.6, 0.45, 0.4, 0.35, 0.3, 0.3, 0.3), alpha=0.15, probe=8):
        self.kmax, self.a, self.alpha, self.probe = kmax, list(prior[:kmax]), alpha, probe
        self.idle = 0

    def rate(self, K):
        base, row, d0, d1 = self.COST
        tok, p = 1.0, 1.0
        for j in range(K):
            p *= self.a[j]
            tok += p
        return tok / (base + K * row + (d0 + d1 * K if K else 0.0))

    def choose(self):
        K = max(range(self.kmax + 1), key=self.rate)
        if K == 0:
            self.idle += 1
            if self.idle >= self.probe:
                self.idle, K = 0, 1
        return K

    def update(self, K, n_acc):
        for j in range(min(K, n_acc + 1)):
            hit = 1.0 if j < n_acc else 0.0
            self.a[j] += self.alpha * (hit - self.a[j])
