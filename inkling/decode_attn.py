"""Decode attention for every slot of a step in one Triton kernel per visit (INKLING_DECODE_ATTN=triton).

Same math as attention.attend_decode (one token per slot, fixed shapes, CUDA-graph safe), without its ~60 small
kernels per slot and visit: program (slot row, KV head) holds the 3 query rows of the head (padded to 16 for
tl.dot) and runs an online softmax over
  - the sink (initial state m = sink logit, l = 1),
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
def _dec_attn(q_ptr, kr_ptr, vr_ptr, km_ptr, vm_ptr, rel_ptr, sink_ptr, pos_ptr, slot_ptr, o_ptr,
              s_kr_s, s_kr_h, s_kr_j, s_km_s, s_km_h, s_km_j, W, ML, scale,
              NKV: tl.constexpr, REP: tl.constexpr, HD: tl.constexpr, EXT: tl.constexpr,
              BN: tl.constexpr, GLOBAL: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.load(slot_ptr + b).to(tl.int64)
    p = tl.load(pos_ptr + b).to(tl.int64)
    r = tl.arange(0, 16)
    rmask = r < REP
    d_ar = tl.arange(0, HD)
    head = h * REP + r                                                  # query head of each row
    q = tl.load(q_ptr + (b * NKV * REP + head[:, None]) * HD + d_ar[None, :], mask=rmask[:, None], other=0.0)
    m = tl.load(sink_ptr + b * NKV * REP + head, mask=rmask, other=0.0).to(tl.float32)
    l = tl.where(rmask, 1.0, 0.0)
    acc = tl.zeros([16, HD], dtype=tl.float32)
    kbase = kr_ptr + s * s_kr_s + h * s_kr_h
    vbase = vr_ptr + s * s_kr_s + h * s_kr_h
    for j0 in range(0, W, BN):
        j = j0 + tl.arange(0, BN)
        k = tl.load(kbase + j[:, None] * s_kr_j + d_ar[None, :])
        v = tl.load(vbase + j[:, None] * s_kr_j + d_ar[None, :])
        dd = (p - j + W) % W                                            # distance of the position in slot j
        bias = tl.load(rel_ptr + (b * NKV * REP + head[:, None]) * EXT + dd[None, :],
                       mask=rmask[:, None] & (dd[None, :] < EXT), other=0.0).to(tl.float32)
        sc = tl.dot(q, tl.trans(k)) * scale + bias
        sc = tl.where(((p - dd) >= 0)[None, :], sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        pr = tl.exp(sc - mn[:, None])
        l = l * a + tl.sum(pr, 1)
        acc = acc * a[:, None] + tl.dot(pr.to(tl.bfloat16), v)
        m = mn
    if GLOBAL:
        far = p - W                                                     # positions <= far are far
        kmb = km_ptr + s * s_km_s + h * s_km_h
        vmb = vm_ptr + s * s_km_s + h * s_km_h
        for j0 in range(0, ML, BN):
            j = j0 + tl.arange(0, BN)
            ok = (j <= far) & (j < ML)
            k = tl.load(kmb + j[:, None] * s_km_j + d_ar[None, :], mask=ok[:, None], other=0.0)
            v = tl.load(vmb + j[:, None] * s_km_j + d_ar[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            sc = tl.where(ok[None, :], sc, float("-inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.exp(m - mn)
            pr = tl.exp(sc - mn[:, None])
            l = l * a + tl.sum(pr, 1)
            acc = acc * a[:, None] + tl.dot(pr.to(tl.bfloat16), v)
            m = mn
    o = acc / l[:, None]
    tl.store(o_ptr + (b * NKV * REP + head[:, None]) * HD + d_ar[None, :], o.to(tl.bfloat16), mask=rmask[:, None])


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
    o = torch.empty_like(q)
    with torch.cuda.device(q.device):
        _dec_attn[(B, nkv)](q.contiguous(), Kr, Vr, Km, Vm, rel.contiguous(), sink.contiguous(), pos, idx, o,
                            Kr.stride(0), Kr.stride(1), Kr.stride(2), Km.stride(0), Km.stride(1), Km.stride(2),
                            W, ml, hd ** -0.5, NKV=nkv, REP=nh // nkv, HD=hd, EXT=rel.shape[-1], BN=64,
                            GLOBAL=bool(visit.is_global and ml > 0), num_warps=4, num_stages=2)
    return o
