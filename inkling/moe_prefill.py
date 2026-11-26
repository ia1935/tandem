"""Grouped MoE GEMM for prefill with the stored NVFP4/MXFP8 weights decoded inside the K loop (sm_86).

y[p, :] = x[a_row[p], :] @ bf16(W[e_p])^T for pairs p sorted by expert and padded per expert to BM rows.
"""
import torch
import triton
import triton.language as tl

from .kernels import _e2m1, _e4m3


@triton.jit
def _grouped(x_ptr, arow_ptr, tile_e_ptr, codes_ptr, scale_ptr, fac_ptr, out_ptr,
             N, K, stride_ce, stride_cr, stride_se, stride_sr,
             NVFP4: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    e = tl.load(tile_e_ptr + pm).to(tl.int64)
    if e < 0:
        return
    rows = pm * BM + tl.arange(0, BM)
    arow = tl.load(arow_ptr + rows)                       # -1 = padding
    amask = arow >= 0
    arow = tl.where(amask, arow, 0).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    nmask = n < N
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    if NVFP4:
        fac = tl.load(fac_ptr + e)
        for k0 in range(0, K, BK):
            j = k0 + 2 * tl.arange(0, BK // 2)
            xe = tl.load(x_ptr + arow[:, None] * K + j[None, :], mask=amask[:, None], other=0.0)
            xo = tl.load(x_ptr + arow[:, None] * K + j[None, :] + 1, mask=amask[:, None], other=0.0)
            jb = k0 // 2 + tl.arange(0, BK // 2)
            byte = tl.load(codes_ptr + e * stride_ce + n[:, None] * stride_cr + jb[None, :],
                           mask=nmask[:, None], other=0).to(tl.int32)
            sb = k0 // 16 + tl.arange(0, BK // 16)
            sc = _e4m3(tl.load(scale_ptr + e * stride_se + n[:, None] * stride_sr + sb[None, :],
                               mask=nmask[:, None], other=0)) * fac
            lo = tl.reshape(tl.reshape(_e2m1(byte & 15), (BN, BK // 16, 8)) * sc[:, :, None], (BN, BK // 2))
            hi = tl.reshape(tl.reshape(_e2m1(byte >> 4), (BN, BK // 16, 8)) * sc[:, :, None], (BN, BK // 2))
            acc = tl.dot(xe, tl.trans(lo.to(tl.bfloat16)), acc)
            acc = tl.dot(xo, tl.trans(hi.to(tl.bfloat16)), acc)
    else:
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            xa = tl.load(x_ptr + arow[:, None] * K + kk[None, :], mask=amask[:, None], other=0.0)
            c = tl.load(codes_ptr + e * stride_ce + n[:, None] * stride_cr + kk[None, :], mask=nmask[:, None],
                        other=0)
            sb = k0 // 32 + tl.arange(0, BK // 32)
            sc = tl.load(scale_ptr + e * stride_se + n[:, None] * stride_sr + sb[None, :], mask=nmask[:, None],
                         other=127).to(tl.float32)
            wv = tl.reshape(tl.reshape(_e4m3(c), (BN, BK // 32, 32)) * tl.exp2(sc - 127.0)[:, :, None], (BN, BK))
            acc = tl.dot(xa, tl.trans(wv.to(tl.bfloat16)), acc)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * N + n[None, :], acc.to(tl.bfloat16),
             mask=amask[:, None] & nmask[None, :])


def plan(idx, n_experts, BM):
    """idx [T, k] expert ids -> (pair order [P_pad] (-1 pad), tile expert [n_tiles] (-1 none), pair->slot map)."""
    dev = idx.device
    flat = idx.flatten()
    P = flat.numel()
    counts = torch.bincount(flat, minlength=n_experts)
    padded = (counts + BM - 1) // BM * BM
    starts = torch.cumsum(padded, 0) - padded                      # padded start of each expert
    order = torch.argsort(flat, stable=True)
    e_sorted = flat[order]
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(P, device=dev) - first[e_sorted]           # position within the expert
    dest = starts[e_sorted] + rank                                 # padded row of each sorted pair
    total = int(padded.sum())
    pair_of_row = torch.full((total,), -1, dtype=torch.long, device=dev)
    pair_of_row[dest] = order
    tile_e = torch.repeat_interleave(torch.arange(n_experts, device=dev), padded // BM)
    return pair_of_row, tile_e.to(torch.int32), total


# best tiles from tests/sweep_moe_prefill (T=2048, 2026-11-26): format -> (BM, BN, BK, warps, stages)
TILES = {True: (128, 64, 64, 4, 2), False: (64, 128, 32, 4, 3)}


def grouped_gemm(m, x, a_row, tile_e, BM, BN=None, BK=None, warps=None, stages=None):
    """m: ExpertMatrix; x [*, K] bf16; a_row [R] (row of x per padded row, -1 pad) -> bf16 [R, m.rows]."""
    _, bn, bk, wp, sg = TILES[m.nvfp4]
    BN, BK, warps, stages = BN or bn, BK or bk, warps or wp, stages or sg
    R = a_row.shape[0]
    out = torch.empty(R, m.rows, dtype=torch.bfloat16, device=x.device)
    fac = m.factor if m.nvfp4 else m.codes
    grid = (R // BM, triton.cdiv(m.rows, BN))
    with torch.cuda.device(x.device):
        _grouped[grid](x, a_row, tile_e, m.codes, m.scale, fac, out, m.rows, m.cols,
                       m.codes.stride(0), m.codes.stride(1), m.scale.stride(0), m.scale.stride(1),
                       NVFP4=m.nvfp4, BM=BM, BN=BN, BK=BK, num_warps=warps, num_stages=stages)
    return out
