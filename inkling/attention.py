"""Relative-bias + sink attention with online-softmax merging across key segments.

Queries are grouped by KV head: q [nkv, R, hd] with R = n_rep * T, row r = g * T + t (head = kv * n_rep + g).
A partial over a key segment is (m, l, acc): running max, normalizer, unnormalized output, all fp32.
The sink is the initial partial: m = sink logit, l = 1, acc = 0 (it absorbs mass and adds no value).
"""
import os
import sys

import torch

BF = torch.bfloat16
F32 = torch.float32
NEG = float("-inf")


def partial(q, K, V, scale, bias=None):
    logits = torch.bmm(q, K.transpose(1, 2)).float() * scale
    if bias is not None:
        logits = logits + bias
    m = logits.amax(-1)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(logits - m_safe[..., None])
    l = p.sum(-1)
    acc = torch.bmm(p.to(V.dtype), V).float()
    return m, l, acc


def merge(a, b):
    m1, l1, a1 = a
    m2, l2, a2 = b
    m = torch.maximum(m1, m2)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    c1 = torch.exp(m1 - m_safe)
    c2 = torch.exp(m2 - m_safe)
    return m, l1 * c1 + l2 * c2, a1 * c1[..., None] + a2 * c2[..., None]


def blocked(q, K, V, scale, state, key_block=8192, row_block=768):
    """Merge a bias-free key segment into state (both on the same device)."""
    R, S = q.shape[1], K.shape[1]
    out_m, out_l, out_a = state
    ms, ls, accs = [], [], []
    for r0 in range(0, R, row_block):
        st = (out_m[:, r0:r0 + row_block], out_l[:, r0:r0 + row_block], out_a[:, r0:r0 + row_block])
        qr = q[:, r0:r0 + row_block]
        for s0 in range(0, S, key_block):
            st = merge(st, partial(qr, K[:, s0:s0 + key_block], V[:, s0:s0 + key_block], scale))
        ms.append(st[0]); ls.append(st[1]); accs.append(st[2])
    return torch.cat(ms, 1), torch.cat(ls, 1), torch.cat(accs, 1)


def cpu_partial_pages(q_cpu, seq, vi, a, b, scale, state_cpu):
    """Decode path: merge host-resident positions [a, b) into a CPU state. q_cpu [nkv, R, hd] bf16."""
    gi = seq.gidx[vi]
    if os.environ.get("INKLING_CPU_ATTN", "cpp" if sys.platform.startswith("linux") else "torch") == "cpp":
        from .cpu_attn import ext
        pages = torch.tensor(list(seq.host_range_pages(a, b)), dtype=torch.int64).view(-1, 3)
        part = ext().cpu_attn(q_cpu.float().contiguous(), seq.pool.K, seq.pool.V, gi, pages, scale)
        return merge(state_cpu, tuple(part))
    st = state_cpu
    for pg, lo, hi in seq.host_range_pages(a, b):
        K = seq.pool.K[pg, gi, :, lo:hi]
        V = seq.pool.V[pg, gi, :, lo:hi]
        st = merge(st, partial(q_cpu, K, V, scale))
    return st


def group_rows(x, nkv, rep):
    """[T, nkv*rep, ...] -> [nkv, rep*T, ...]"""
    T = x.shape[0]
    x = x.view(T, nkv, rep, *x.shape[2:])
    x = x.permute(1, 2, 0, *range(3, x.dim()))
    return x.reshape(nkv, rep * T, *x.shape[3:])


def ungroup_rows(x, T, nkv, rep):
    """[nkv, rep*T, hd] -> [T, nkv*rep, hd]"""
    hd = x.shape[-1]
    return x.view(nkv, rep, T, hd).permute(2, 0, 1, 3).reshape(T, nkv * rep, hd)


def near_bias(rel_g, q_pos, k_pos, window, is_global):
    """rel_g [nkv, R, extent] fp32; q_pos [R] ; k_pos [S] -> bias [nkv, R, S] with -inf masks."""
    d = q_pos[:, None] - k_pos[None, :]
    ext = rel_g.shape[-1]
    inside = (d >= 0) & (d < ext)
    b = rel_g.gather(-1, d.clamp(0, ext - 1).expand(rel_g.shape[0], -1, -1))
    b = torch.where(inside, b, torch.zeros_like(b))
    valid = (d >= 0) if is_global else inside & (d < window)
    return b.masked_fill(~valid, NEG)


def attend(cfg, seq, visit, q, k, v, rel, sink, pos0):
    """q [T,nh,hd] bf16, k/v [T,nkv,hd] bf16, rel [T,nh,ext] bf16, sink [T,nh] bf16 -> [T,nh,hd] bf16.

    Also stores the chunk's k/v in the sequence state.
    """
    T, nh, hd = q.shape
    nkv = cfg.n_kv
    rep = nh // nkv
    dev = q.device
    scale = hd ** -0.5
    W = cfg.window
    vi = visit.index
    qg = group_rows(q, nkv, rep)                      # [nkv, R, hd]
    relg = group_rows(rel, nkv, rep).float()          # [nkv, R, ext]
    sinkg = group_rows(sink[..., None], nkv, rep)[..., 0].float()   # [nkv, R]
    kt = k.transpose(0, 1).contiguous()               # [nkv, T, hd]
    vt = v.transpose(0, 1).contiguous()
    R = qg.shape[1]
    q_pos = (torch.arange(T, device=dev) + pos0).repeat(rep)        # [R]
    state = (sinkg, torch.ones_like(sinkg), torch.zeros(nkv, R, hd, dtype=F32, device=dev))

    near_start = max(0, pos0 - (W - 1))
    if visit.is_global:
        # far segment [0, near_start): no bias, every key visible to every query
        if near_start > 0:
            g = min(near_start, seq.gpu_ctx) if vi in seq.glob_gpu else 0
            if g > 0:
                Kg, Vg = seq.glob_gpu[vi]
                state = blocked(qg, Kg[:, :g], Vg[:, :g], scale, state)
            if near_start > g:
                if T == 1:   # decode: attend over host RAM on the CPU, only q and the partial cross PCIe
                    cs = tuple(x.cpu() for x in state)
                    cs = cpu_partial_pages(qg.cpu(), seq, vi, g, near_start, scale, cs)
                    state = tuple(x.to(dev) for x in cs)
                else:        # prefill: stream host pages to the GPU
                    for pg, lo, hi in seq.host_range_pages(g, near_start):
                        gi = seq.gidx[vi]
                        Kp = seq.pool.K[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
                        Vp = seq.pool.V[pg, gi].to(dev, non_blocking=True)[:, lo:hi]
                        state = blocked(qg, Kp, Vp, scale, state)
        Kpast, Vpast = seq.gather_global(vi, near_start, pos0, dev)
    else:
        if pos0 > near_start:
            Kr, Vr = seq.local[vi]
            idx = torch.arange(near_start, pos0, device=dev) % W
            Kpast, Vpast = Kr[:, idx], Vr[:, idx]
        else:
            Kpast = Vpast = None

    # near segment: stored [near_start, pos0) + current chunk, with relative bias and causal/window mask
    if Kpast is not None:
        Kn, Vn = torch.cat([Kpast, kt], 1), torch.cat([Vpast, vt], 1)
    else:
        Kn, Vn = kt, vt
    k_pos = torch.arange(near_start, pos0 + T, device=dev)
    rows = max(1, (64 << 20) // (nkv * Kn.shape[1] * 4))
    ms, ls, accs = [], [], []
    for r0 in range(0, R, rows):
        r1 = min(R, r0 + rows)
        bias = near_bias(relg[:, r0:r1], q_pos[r0:r1], k_pos, W, visit.is_global)
        st = (state[0][:, r0:r1], state[1][:, r0:r1], state[2][:, r0:r1])
        st = merge(st, partial(qg[:, r0:r1], Kn, Vn, scale, bias))
        ms.append(st[0]); ls.append(st[1]); accs.append(st[2])
    m, l, acc = torch.cat(ms, 1), torch.cat(ls, 1), torch.cat(accs, 1)
    out = (acc / l[..., None]).to(BF)

    # store this chunk's k/v
    if visit.is_global:
        seq.write_global(vi, pos0, kt, vt)
    else:
        Kr, Vr = seq.local[vi]
        n = min(T, W)
        idx = torch.arange(pos0 + T - n, pos0 + T, device=dev) % W
        Kr[:, idx] = kt[:, T - n:]
        Vr[:, idx] = vt[:, T - n:]
    return ungroup_rows(out, T, nkv, rep)
