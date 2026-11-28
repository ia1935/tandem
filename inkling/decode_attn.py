"""Decode attention for every slot of a step in two Triton kernels per visit (INKLING_DECODE_ATTN=triton).

Same math as attention.attend_decode (one token per slot, fixed shapes, CUDA-graph safe), without its ~60 small
kernels per slot and visit. Flash-decoding: program (slot row, KV head, split) holds the 3 query rows of the head
(padded to 16 for tl.dot) and runs an online softmax over its share of the keys; _dec_combine merges the splits.
Keys:
  - the sink (initial state m = sink logit, l = 1; merged in _dec_combine),
  - the slot's ring of the last W positions with the relative bias (ring slot j holds position p - d,
    d = (p - j) mod W, masked when p - d < 0),
  - global visits only: the first `ml` mirror positions that are far (position <= p - W), no bias.
K/V of the new token are written to ring / mirror / stage with one index_put each before the kernel.
Host-RAM attention (positions past the mirror) still goes through the per-slot path.
"""
import torch
import triton
import triton.language as tl

BF = torch.bfloat16


@triton.jit
def _dec_attn(q_ptr, kr_ptr, vr_ptr, km_ptr, vm_ptr, rel_ptr, pos_ptr, slot_ptr, pm_ptr, pl_ptr, pa_ptr,
              bk_ptr, bv_ptr, s_kr_s, s_kr_h, s_kr_j, s_km_s, s_km_h, s_km_j, W, ML, BPS, scale,
              NKV: tl.constexpr, REP: tl.constexpr, HD: tl.constexpr, EXT: tl.constexpr,
              BN: tl.constexpr, SPLIT: tl.constexpr, VERIFY: tl.constexpr, LOCAL: tl.constexpr):
    """Program (row b, KV head h, split sp): online softmax over key blocks [sp*BPS, (sp+1)*BPS) of the key
    space ring (W) + mirror (ML); writes the partial (m, l, acc) for _dec_combine.
    Decode: the ring already holds the row's token (newest position = p). VERIFY: rows b are consecutive tokens
    p0+b of one slot, the ring is untouched (newest position p0-1) and split 0 also attends to the block's own
    keys (bk/bv [rows, NKV, HD]) causally."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    s = tl.load(slot_ptr + b).to(tl.int64)
    p = tl.load(pos_ptr + b).to(tl.int64)
    pa = p - b - 1 if VERIFY else p                                     # newest position held by the ring
    r = tl.arange(0, 16)
    rmask = r < REP
    d_ar = tl.arange(0, HD)
    head = h * REP + r                                                  # query head of each row
    q = tl.load(q_ptr + (b * NKV * REP + head[:, None]) * HD + d_ar[None, :], mask=rmask[:, None], other=0.0)
    m = tl.full([16], float("-inf"), dtype=tl.float32)
    l = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HD], dtype=tl.float32)
    far = pa - W                                                        # mirror positions <= far are far
    for blk in range(sp * BPS, (sp + 1) * BPS):
        j0 = blk * BN
        if j0 < W:                                                      # ring block, relative bias
            j = j0 + tl.arange(0, BN)
            base = s * s_kr_s + h * s_kr_h + j[:, None] * s_kr_j + d_ar[None, :]
            k = tl.load(kr_ptr + base)
            v = tl.load(vr_ptr + base)
            kp = pa - (pa - j + W) % W                                  # position held by ring slot j
            dd = p - kp
            bias = tl.load(rel_ptr + (b * NKV * REP + head[:, None]) * EXT + dd[None, :],
                           mask=rmask[:, None] & (dd[None, :] < EXT), other=0.0).to(tl.float32)
            sc = tl.dot(q, tl.trans(k)) * scale + bias
            ok = kp >= 0
            if LOCAL:
                ok = ok & (dd < W)
            sc = tl.where(ok[None, :], sc, float("-inf"))
        else:                                                           # far mirror block, no bias
            j = j0 - W + tl.arange(0, BN)
            ok = (j <= far) & (j < ML)
            base = s * s_km_s + h * s_km_h + j[:, None] * s_km_j + d_ar[None, :]
            k = tl.load(km_ptr + base, mask=ok[:, None], other=0.0)
            v = tl.load(vm_ptr + base, mask=ok[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            sc = tl.where(ok[None, :], sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        ms = tl.where(mn == float("-inf"), 0.0, mn)
        a = tl.exp(m - ms)
        pr = tl.exp(sc - ms[:, None])
        l = l * a + tl.sum(pr, 1)
        acc = acc * a[:, None] + tl.dot(pr.to(tl.bfloat16), v)
        m = mn
    if VERIFY:
        if sp == 0:                                                     # the block itself, causal
            c = tl.arange(0, 16)
            okc = c <= b
            base = (c[:, None] * NKV + h) * HD + d_ar[None, :]
            k = tl.load(bk_ptr + base, mask=okc[:, None], other=0.0)
            v = tl.load(bv_ptr + base, mask=okc[:, None], other=0.0)
            dc = b - c
            bias = tl.load(rel_ptr + (b * NKV * REP + head[:, None]) * EXT + dc[None, :],
                           mask=rmask[:, None] & okc[None, :] & (dc[None, :] < EXT), other=0.0).to(tl.float32)
            sc = tl.dot(q, tl.trans(k)) * scale + bias
            sc = tl.where(okc[None, :], sc, float("-inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            ms = tl.where(mn == float("-inf"), 0.0, mn)
            a = tl.exp(m - ms)
            pr = tl.exp(sc - ms[:, None])
            l = l * a + tl.sum(pr, 1)
            acc = acc * a[:, None] + tl.dot(pr.to(tl.bfloat16), v)
            m = mn
    o = ((b * NKV + h) * SPLIT + sp) * 16 + r
    tl.store(pm_ptr + o, m)
    tl.store(pl_ptr + o, l)
    tl.store(pa_ptr + o[:, None] * HD + d_ar[None, :], acc)


@triton.jit
def _dec_combine(pm_ptr, pl_ptr, pa_ptr, sink_ptr, o_ptr,
                 NKV: tl.constexpr, REP: tl.constexpr, HD: tl.constexpr, SPLIT: tl.constexpr):
    """Merge the SPLIT partials of (row b, KV head h) with the sink (m = sink logit, l = 1, acc = 0)."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.arange(0, 16)
    rmask = r < REP
    d_ar = tl.arange(0, HD)
    head = h * REP + r
    m = tl.load(sink_ptr + b * NKV * REP + head, mask=rmask, other=0.0).to(tl.float32)
    l = tl.where(rmask, 1.0, 0.0)
    acc = tl.zeros([16, HD], dtype=tl.float32)
    for sp in range(SPLIT):
        o = ((b * NKV + h) * SPLIT + sp) * 16 + r
        m2 = tl.load(pm_ptr + o)
        l2 = tl.load(pl_ptr + o)
        a2 = tl.load(pa_ptr + o[:, None] * HD + d_ar[None, :])
        mn = tl.maximum(m, m2)
        c1 = tl.exp(m - mn)
        c2 = tl.where(m2 == float("-inf"), 0.0, tl.exp(m2 - mn))
        l = l * c1 + l2 * c2
        acc = acc * c1[:, None] + a2 * c2[:, None]
        m = mn
    out = acc / l[:, None]
    tl.store(o_ptr + (b * NKV * REP + head[:, None]) * HD + d_ar[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


SPLIT = 8
BN = 64


def attend_decode_batched(cfg, st, visit, idx, pos, q, k, v, rel, sink):
    """idx [B] slot ids, pos [B] positions (device long); q [B,nh,hd], k/v [B,nkv,hd], rel [B,nh,ext], sink
    [B,nh] bf16 -> [B, nh, hd] bf16. Writes the new K/V (ring, and for global visits mirror + stage)."""
    B, nh, hd = q.shape
    nkv, W, vi = cfg.n_kv, cfg.window, visit.index
    heads = st.heads_ar[q.device]
    Kr, Vr = st.ring[vi]
    rj = torch.remainder(pos, W)
    Kr.index_put_((idx[:, None], heads[None, :], rj[:, None]), k)
    Vr.index_put_((idx[:, None], heads[None, :], rj[:, None]), v)
    ml, Km, Vm = 0, Kr, Vr
    if visit.is_global:
        ks, vs = st.stage[vi]
        ks.index_copy_(0, idx, k)
        vs.index_copy_(0, idx, v)
        if vi in st.mirror:
            Km, Vm = st.mirror[vi]
            wj = torch.clamp(pos, max=st.gpu_ctx)
            Km.index_put_((idx[:, None], heads[None, :], wj[:, None]), k)
            Vm.index_put_((idx[:, None], heads[None, :], wj[:, None]), v)
            ml = min(st.gpu_ctx, getattr(st, "decode_mlen", st.gpu_ctx))
    return _launch(q, Kr, Vr, Km, Vm, rel, sink, pos, idx, W, ml, nkv, False, not visit.is_global, None, None)


def attend_verify(cfg, st, visit, idx, pos, q, k, v, rel, sink):
    """T consecutive tokens of one slot (idx = slot repeated, pos = p0..p0+T-1), T <= 16: attends to the slot's
    ring and far mirror as they are plus the block causally; writes nothing (spec.commit does)."""
    nkv, W, vi = cfg.n_kv, cfg.window, visit.index
    Kr, Vr = st.ring[vi]
    ml, Km, Vm = 0, Kr, Vr
    if visit.is_global and vi in st.mirror:
        Km, Vm = st.mirror[vi]
        ml = min(st.gpu_ctx, getattr(st, "decode_mlen", st.gpu_ctx))
    return _launch(q, Kr, Vr, Km, Vm, rel, sink, pos, idx, W, ml, nkv, True, not visit.is_global,
                   k.contiguous(), v.contiguous())


def _launch(q, Kr, Vr, Km, Vm, rel, sink, pos, idx, W, ml, nkv, verify, local, bk, bv):
    B, nh, hd = q.shape
    o = torch.empty_like(q)
    nblk = (W + ml) // BN
    bps = (nblk + SPLIT - 1) // SPLIT
    pm = torch.empty(B * nkv * SPLIT * 16, dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    pa = torch.empty(B * nkv * SPLIT * 16, hd, dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        _dec_attn[(B, nkv, SPLIT)](q.contiguous(), Kr, Vr, Km, Vm, rel.contiguous(), pos, idx, pm, pl, pa,
                                   q if bk is None else bk, q if bv is None else bv,
                                   Kr.stride(0), Kr.stride(1), Kr.stride(2), Km.stride(0), Km.stride(1),
                                   Km.stride(2), W, ml, bps, hd ** -0.5, NKV=nkv, REP=nh // nkv, HD=hd,
                                   EXT=rel.shape[-1], BN=BN, SPLIT=SPLIT, VERIFY=verify, LOCAL=local,
                                   num_warps=4, num_stages=2)
        _dec_combine[(B, nkv)](pm, pl, pa, sink.contiguous(), o, NKV=nkv, REP=nh // nkv, HD=hd, SPLIT=SPLIT,
                               num_warps=4)
    return o
