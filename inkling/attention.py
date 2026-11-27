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


FAR_KB = 4096   # fixed key block for the flex far segment (one compiled shape per chunk length)


def far_flex(q, K, V, scale, state, T):
    """Bias-free, fully visible key segment via FlexAttention, in fixed FAR_KB blocks (tail padded, masked
    with a tensor length so it never recompiles). q [nkv, R=rep*T, hd]; K/V [nkv, S, hd]."""
    flex, create_block_mask = _flex()
    nkv, R, hd = q.shape
    rep = R // T
    qh = q.view(nkv, rep, T, hd).reshape(1, nkv * rep, T, hd)
    S = K.shape[1]
    for s0 in range(0, S, FAR_KB):
        n = min(FAR_KB, S - s0)
        Kb, Vb = K[:, s0:s0 + n], V[:, s0:s0 + n]
        if n < FAR_KB:
            pad = Kb.new_zeros(nkv, FAR_KB - n, hd)
            Kb, Vb = torch.cat([Kb, pad], 1), torch.cat([Vb, pad], 1)
        n_t = torch.tensor(n, device=q.device)
        bm = create_block_mask(lambda b, h, qi, kv: kv < n_t, 1, None, T, FAR_KB, device=q.device)
        o, lse = flex(qh, Kb[None].to(qh.dtype), Vb[None].to(qh.dtype), block_mask=bm, enable_gqa=True,
                      return_lse=True, scale=scale, kernel_options=kernel_options("far"))
        o = o[0].float().reshape(nkv, R, hd)
        lse = lse[0].float().reshape(nkv, R)
        state = merge(state, (lse, torch.ones_like(lse), o))
    return state


def blocked(q, K, V, scale, state, key_block=8192, row_block=768, T=None):
    """Merge a bias-free key segment into state (both on the same device)."""
    if (T is not None and os.environ.get("INKLING_ATTN", "torch") == "flex"
            and os.environ.get("INKLING_FAR_FLEX", "1") == "1"):
        return far_flex(q, K, V, scale, state, T)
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


def cpu_partial_pages(q_cpu, st, s, vi, a, b, scale, state_cpu):
    """Decode path: merge host-resident positions [a, b) of slot s into a CPU state. q_cpu [nkv, R, hd]."""
    gi = st.gidx[vi]
    pool = st.pool
    if os.environ.get("INKLING_CPU_ATTN", "cpp" if sys.platform.startswith("linux") else "torch") == "cpp":
        from .cpu_attn import ext
        pages = torch.tensor(list(st.host_range_pages(s, a, b)), dtype=torch.int64).view(-1, 3)
        part = ext().cpu_attn(q_cpu.float().contiguous(), pool.K, pool.V, pool.Ks, pool.Vs, gi, pages, scale)
        return merge(state_cpu, tuple(part))
    acc = state_cpu
    for pg, lo, hi in st.host_range_pages(s, a, b):
        K, V = pool.read(pg, gi, lo, hi, torch.device("cpu"))
        acc = merge(acc, partial(q_cpu.float(), K.float(), V.float(), scale))
    return acc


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


_FLEX = {}


def kernel_options(kind):
    """INKLING_FLEX_NEAR / INKLING_FLEX_FAR = "BLOCK_M=64,BLOCK_N=32,num_warps=4,num_stages=2" (empty = defaults)."""
    key = "opts_" + kind
    if key not in _FLEX:
        spec = os.environ.get("INKLING_FLEX_" + kind.upper(), "")
        _FLEX[key] = {k: int(v) for k, v in (kv.split("=") for kv in spec.split(",") if kv)} or None
    return _FLEX[key]


def _flex():
    if "fn" not in _FLEX:
        import torch._dynamo
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=os.environ.get("INKLING_FLEX_DYNAMIC", "1") == "1")
        _FLEX["mask"] = create_block_mask
    return _FLEX["fn"], _FLEX["mask"]


def near_flex(q, Kn, Vn, rel, sink, pos0, near_start, window, is_global):
    """Near segment + sink with FlexAttention. q [T,nh,hd], Kn/Vn [nkv,S,hd], rel [T,nh,ext], sink [T,nh].
    Returns the partial (m, l, acc) in grouped-row layout [nkv, rep*T(, hd)]."""
    flex, create_block_mask = _flex()
    T, nh, hd = q.shape
    nkv, S, _ = Kn.shape
    rep = nh // nkv
    ext = rel.shape[-1]
    dev = q.device
    zero = torch.zeros(nkv, 1, hd, dtype=Kn.dtype, device=dev)      # sink key/value at index S
    K = torch.cat([Kn, zero], 1)[None]
    V = torch.cat([Vn, zero], 1)[None]
    rel = rel.contiguous()                                           # [T, nh, ext] bf16, read in-kernel (no copy)
    sinkh = sink.t().float().contiguous()                            # [nh, T]
    # tensors, not Python ints, so a new chunk position does not trigger a recompile
    off = torch.tensor(pos0 - near_start, device=dev)                # q_idx -> key index of the same position
    S_t = torch.tensor(S, device=dev)

    def score_mod(score, b, h, qi, kv):
        d = qi + off - kv
        bias = torch.where((d >= 0) & (d < ext), rel[qi, h, d.clamp(0, ext - 1)], 0.0)
        return torch.where(kv == S_t, sinkh[h, qi], score + bias)

    def mask_mod(b, h, qi, kv):
        d = qi + off - kv
        ok = (d >= 0) if is_global else ((d >= 0) & (d < window))
        return ok | (kv == S_t)

    bm = create_block_mask(mask_mod, 1, None, T, S + 1, device=dev)
    o, lse = flex(q.transpose(0, 1)[None], K, V, score_mod=score_mod, block_mask=bm, enable_gqa=True,
                  return_lse=True, scale=hd ** -0.5, kernel_options=kernel_options("near"))
    o = o[0].float().view(nkv, rep, T, hd).reshape(nkv, rep * T, hd)
    lse = lse[0].float().view(nkv, rep * T)
    return lse, torch.ones_like(lse), o


def attend(cfg, st, s, visit, q, k, v, rel, sink, pos0):
    """Slot s: q [T,nh,hd] bf16, k/v [T,nkv,hd] bf16, rel [T,nh,ext] bf16, sink [T,nh] bf16 -> [T,nh,hd] bf16.

    Keys: far segment [0, near_start) from the GPU mirror then host pages (global visits only), near segment
    [near_start, pos0) from the ring, then the chunk itself. Also stores the chunk's k/v.
    """
    T, nh, hd = q.shape
    nkv = cfg.n_kv
    rep = nh // nkv
    dev = q.device
    scale = hd ** -0.5
    W = cfg.window
    vi = visit.index
    qg = group_rows(q, nkv, rep)                      # [nkv, R, hd]
    sinkg = group_rows(sink[..., None], nkv, rep)[..., 0].float()   # [nkv, R]
    kt = k.transpose(0, 1).contiguous()               # [nkv, T, hd]
    vt = v.transpose(0, 1).contiguous()
    R = qg.shape[1]
    q_pos = (torch.arange(T, device=dev) + pos0).repeat(rep)        # [R]
    use_flex = os.environ.get("INKLING_ATTN", "torch") == "flex"
    if use_flex:
        state = (torch.full_like(sinkg, NEG), torch.zeros_like(sinkg), torch.zeros(nkv, R, hd, dtype=F32, device=dev))
    else:
        state = (sinkg, torch.ones_like(sinkg), torch.zeros(nkv, R, hd, dtype=F32, device=dev))

    near_start = max(0, pos0 - (W - 1))
    if visit.is_global and near_start > 0:
        g = st.mirror_len(s, vi, near_start)
        if g > 0:
            Kg, Vg = st.mirror[vi]
            state = blocked(qg, Kg[s, :, :g], Vg[s, :, :g], scale, state, T=T if T > 1 else None)
        if near_start > g:
            if T == 1:   # decode: attend over host RAM on the CPU, only q and the partial cross PCIe
                cs = tuple(x.cpu() for x in state)
                cs = cpu_partial_pages(qg.cpu(), st, s, vi, g, near_start, scale, cs)
                state = tuple(x.to(dev) for x in cs)
            else:        # prefill: stream host pages to the GPU
                gi = st.gidx[vi]
                for pg, lo, hi in st.host_range_pages(s, g, near_start):
                    Kp, Vp = st.pool.read(pg, gi, lo, hi, dev)
                    state = blocked(qg, Kp, Vp, scale, state, T=T)

    # near segment: ring [near_start, pos0) + current chunk, with relative bias and causal/window mask
    if pos0 > near_start:
        Kpast, Vpast = st.read_ring(s, vi, near_start, pos0)
        Kn, Vn = torch.cat([Kpast, kt], 1), torch.cat([Vpast, vt], 1)
    else:
        Kn, Vn = kt, vt
    if use_flex:                 # sink lives in the flex partial; `state` holds only the far segment
        m, l, acc = merge(state, near_flex(q, Kn, Vn, rel, sink, pos0, near_start, W, visit.is_global))
        out = (acc / l[..., None]).to(BF)
        if visit.is_global:
            st.write_global(s, vi, pos0, kt, vt)
        st.write_ring(s, vi, pos0, kt, vt)
        return ungroup_rows(out, T, nkv, rep)
    relg = group_rows(rel, nkv, rep).float()          # [nkv, R, ext] (torch path only: 4 bytes x T x nh x ext)
    k_pos = torch.arange(near_start, pos0 + T, device=dev)
    rows = max(1, (64 << 20) // (nkv * Kn.shape[1] * 4))
    ms, ls, accs = [], [], []
    for r0 in range(0, R, rows):
        r1 = min(R, r0 + rows)
        bias = near_bias(relg[:, r0:r1], q_pos[r0:r1], k_pos, W, visit.is_global)
        sub = (state[0][:, r0:r1], state[1][:, r0:r1], state[2][:, r0:r1])
        sub = merge(sub, partial(qg[:, r0:r1], Kn, Vn, scale, bias))
        ms.append(sub[0]); ls.append(sub[1]); accs.append(sub[2])
    m, l, acc = torch.cat(ms, 1), torch.cat(ls, 1), torch.cat(accs, 1)
    out = (acc / l[..., None]).to(BF)

    if visit.is_global:
        st.write_global(s, vi, pos0, kt, vt)
    st.write_ring(s, vi, pos0, kt, vt)
    return ungroup_rows(out, T, nkv, rep)


def _partial_logits(logits, V):
    """logits [nkv, rep, S] fp32 (with -inf masks), V [nkv, S, hd] -> partial (m, l, acc)."""
    m = logits.amax(-1)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(logits - m_safe[..., None])
    return m, p.sum(-1), torch.matmul(p.to(V.dtype), V).float()


def attend_decode(cfg, st, s, visit, q, k, v, rel, sink, p, p_int=None):
    """One decode token of slot s with fixed shapes and no host syncs (CUDA-graph safe when p_int is None).

    q [nh,hd], k/v [nkv,hd], rel [nh,ext], sink [nh] (bf16); p: 0-dim long device tensor = position.
    Near segment = the slot's ring (current token written first; ring slot j holds position p-((p-j) mod W)).
    Far segment (global) = mirror positions <= p-W (masked over the whole mirror), then host pages when
    p_int is given and the far segment extends past the mirror. Global K/V go to the stage buffer; the
    host pool is updated by State.flush_stage after the step.
    """
    nh, hd = q.shape
    nkv = cfg.n_kv
    rep = nh // nkv
    W = cfg.window
    vi = visit.index
    dev = q.device
    scale = hd ** -0.5
    qg = q.view(nkv, rep, hd)
    sinkg = sink.view(nkv, rep).float()
    state = (sinkg, torch.ones_like(sinkg), torch.zeros(nkv, rep, hd, dtype=F32, device=dev))

    Kr, Vr = st.ring[vi]
    Kr, Vr = Kr[s], Vr[s]                                     # [nkv, W, hd] views
    slot = torch.remainder(p, W).view(1)
    Kr.index_copy_(1, slot, k.view(nkv, 1, hd))
    Vr.index_copy_(1, slot, v.view(nkv, 1, hd))
    j = st.ring_j[dev]
    pj = p - torch.remainder(p - j, W)                        # position held by ring slot j
    d = p - pj                                                # 0..W-1
    ext = rel.shape[-1]
    relg = rel.view(nkv, rep, ext).float()
    bias = relg.gather(-1, d.clamp(max=ext - 1).view(1, 1, W).expand(nkv, rep, W))
    bias = torch.where((d < ext).view(1, 1, W), bias, torch.zeros_like(bias))
    logits = torch.matmul(qg, Kr.transpose(1, 2)).float() * scale + bias
    logits = logits.masked_fill((pj < 0).view(1, 1, W), NEG)
    state = merge(state, _partial_logits(logits, Vr))

    if visit.is_global:
        ks, vs = st.stage[vi]
        ks[s].copy_(k)
        vs[s].copy_(v)
        cap = st.gpu_ctx
        if vi in st.mirror:
            Kg, Vg = st.mirror[vi]
            widx = torch.clamp(p, max=cap).view(1)
            Kg[s].index_copy_(1, widx, k.view(nkv, 1, hd))
            Vg[s].index_copy_(1, widx, v.view(nkv, 1, hd))
            # read only the first `ml` mirror positions (a bucket set per step by the decoder, baked into the
            # graph); positions past it are not far yet for any slot in this step
            ml = min(cap, getattr(st, "decode_mlen", cap))
            if ml > 0:
                Km, Vm = Kg[s][:, :ml], Vg[s][:, :ml]
                far = st.mirror_j[dev][:ml] <= p - W
                lg = torch.matmul(qg, Km.transpose(1, 2)).float() * scale
                lg = lg.masked_fill(~far.view(1, 1, ml), NEG)
                state = merge(state, _partial_logits(lg, Vm))
        if p_int is None and getattr(st, "decode_host", False):
            # graph-captured host attention: D2H q + partial, C++ host node merges the host pages, H2D back
            from .cpu_attn import launch_host
            hb = st.host_node(vi, s, nkv, rep, hd, scale)
            m0, l0, a0 = state
            hb["q"].copy_(qg.float(), non_blocking=True)
            hb["m"].copy_(m0, non_blocking=True)
            hb["l"].copy_(l0, non_blocking=True)
            hb["acc"].copy_(a0, non_blocking=True)
            launch_host(hb["ctx"], torch.cuda.current_stream(dev).cuda_stream)
            state = tuple(hb[n].to(dev, non_blocking=True) for n in ("m", "l", "acc"))
        elif p_int is not None and p_int - W + 1 > cap:        # far segment continues in host RAM (eager)
            cs = tuple(x.cpu() for x in state)
            cs = cpu_partial_pages(qg.cpu(), st, s, vi, cap, p_int - W + 1, scale, cs)
            state = tuple(x.to(dev) for x in cs)
    m, l, acc = state
    return (acc / l[..., None]).to(BF).view(nh, hd)
