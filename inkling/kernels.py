"""Triton kernels for the stored expert formats (sm_86: no native fp4/fp8, decoded arithmetically).

moe_gemv: y[p, r] = sum_k W[e_p, r, k] * x[xi_p, k] for a list of (expert, input-row) pairs.
          bits 0/1: weight values rounded to bf16 first (bit-identical to transformers' dequantized weights);
          bits 2: unrounded weights, scales applied per block (faster, tiny difference, see tests/test_kernels).
dequant:  bf16 [n, rows, K] for a list of experts (prefill path, followed by cuBLAS matmuls).
K must be a multiple of BK (2304 and 1152 are multiples of 128).
"""
import torch
import triton
import triton.language as tl

BK = 128


@triton.jit
def _e2m1(n):
    mag = n & 7
    e = mag >> 1
    m = (mag & 1).to(tl.float32)
    v = tl.where(e == 0, 0.5 * m, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * m))
    return tl.where((n & 8) != 0, -v, v)


@triton.jit
def _e2m1_bits(n):
    """E2M1 nibble -> fp32 by building the bit pattern (no exp2): e>0: 2^(e-1)(1+m/2); e=0: m/2."""
    s = (n & 8).to(tl.uint32) << 28
    e = ((n >> 1) & 3).to(tl.uint32)
    m = (n & 1).to(tl.uint32)
    norm = ((e + 126) << 23) | (m << 22)
    sub = tl.where(m != 0, 126 << 23, 0).to(tl.uint32)
    return (s | tl.where(e != 0, norm, sub)).to(tl.float32, bitcast=True)


@triton.jit
def _e2m1_h(n):
    """E2M1 nibble -> fp32 value * 2^-14, exact: the 4 bits placed in an fp16 pattern (s at 15, e1e0m at 11..9)
    are the same number scaled by 2^-14, subnormal (e=0) included. 6 ops instead of ~14."""
    h = ((n & 7) << 9) | ((n & 8) << 12)
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _e4m3_h(b):
    """E4M3 byte -> fp32 value * 2^-8, exact (fp16 pattern s at 15, eeeemmm at 13..7; subnormals included)."""
    b = b.to(tl.int32)
    h = ((b & 127) << 7) | ((b & 128) << 8)
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _e4m3(b):
    b = b.to(tl.int32)
    e = (b >> 3) & 15
    m = (b & 7).to(tl.float32)
    v = tl.where(e == 0, m * 0.001953125, tl.exp2((e - 7).to(tl.float32)) * (1.0 + m * 0.125))
    return tl.where((b & 128) != 0, -v, v)


@triton.jit
def _nvfp4_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se, stride_sr, fac,
                BR: tl.constexpr, BK: tl.constexpr, BITS: tl.constexpr = True):
    """bf16-rounded weights for columns k0..k0+BK as (even, odd) fp32 tiles [BR, BK//16, 8]."""
    BKB: tl.constexpr = BK // 2
    jb = k0 // 2 + tl.arange(0, BKB)
    byte = tl.load(codes_ptr + e * stride_ce + rows[:, None] * stride_cr + jb[None, :],
                   mask=rmask[:, None], other=0).to(tl.int32)
    sb = k0 // 16 + tl.arange(0, BK // 16)
    sc = _e4m3(tl.load(scale_ptr + e * stride_se + rows[:, None] * stride_sr + sb[None, :],
                       mask=rmask[:, None], other=0)) * fac
    if BITS:
        lo = tl.reshape(_e2m1_bits(byte & 15), (BR, BK // 16, 8)) * sc[:, :, None]
        hi = tl.reshape(_e2m1_bits(byte >> 4), (BR, BK // 16, 8)) * sc[:, :, None]
    else:
        lo = tl.reshape(_e2m1(byte & 15), (BR, BK // 16, 8)) * sc[:, :, None]
        hi = tl.reshape(_e2m1(byte >> 4), (BR, BK // 16, 8)) * sc[:, :, None]
    return lo.to(tl.bfloat16).to(tl.float32), hi.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mxfp8_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se, stride_sr,
                BR: tl.constexpr, BK: tl.constexpr):
    kk = k0 + tl.arange(0, BK)
    c = tl.load(codes_ptr + e * stride_ce + rows[:, None] * stride_cr + kk[None, :], mask=rmask[:, None], other=0)
    sb = k0 // 32 + tl.arange(0, BK // 32)
    sc = tl.load(scale_ptr + e * stride_se + rows[:, None] * stride_sr + sb[None, :],
                 mask=rmask[:, None], other=127).to(tl.float32)
    w = tl.reshape(_e4m3(c), (BR, BK // 32, 32)) * tl.exp2(sc - 127.0)[:, :, None]
    return w.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gemv(codes_ptr, scale_ptr, fac_ptr, x_ptr, xi_ptr, ei_ptr, out_ptr, ROWS, K,
          stride_ce, stride_cr, stride_se, stride_sr,
          NVFP4: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, BITS: tl.constexpr):
    p = tl.program_id(0)
    rb = tl.program_id(1)
    e = tl.load(ei_ptr + p).to(tl.int64)
    xi = tl.load(xi_ptr + p).to(tl.int64)
    rows = rb * BR + tl.arange(0, BR)
    rmask = rows < ROWS
    acc = tl.zeros([BR], dtype=tl.float32)
    xrow = x_ptr + xi * K
    if BITS == 2:
        # fast path: unrounded weights, block scale applied once per 16 (NVFP4) / 32 (MXFP8) products
        if NVFP4:
            fac = tl.load(fac_ptr + e) * 16384.0
            for k0 in range(0, K, BK):
                jb = k0 // 2 + tl.arange(0, BK // 2)
                byte = tl.load(codes_ptr + e * stride_ce + rows[:, None] * stride_cr + jb[None, :],
                               mask=rmask[:, None], other=0).to(tl.int32)
                sb = k0 // 16 + tl.arange(0, BK // 16)
                sc = _e4m3(tl.load(scale_ptr + e * stride_se + rows[:, None] * stride_sr + sb[None, :],
                                   mask=rmask[:, None], other=0))
                lo = tl.reshape(_e2m1_h(byte & 15), (BR, BK // 16, 8))
                hi = tl.reshape(_e2m1_h(byte >> 4), (BR, BK // 16, 8))
                j = k0 + 2 * tl.arange(0, BK // 2)
                xe = tl.reshape(tl.load(xrow + j).to(tl.float32), (BK // 16, 8))
                xo = tl.reshape(tl.load(xrow + j + 1).to(tl.float32), (BK // 16, 8))
                part = tl.sum(lo * xe[None, :, :] + hi * xo[None, :, :], axis=2)          # [BR, BK//16]
                acc += tl.sum(part * sc, axis=1)
            acc = acc * fac
        else:
            for k0 in range(0, K, BK):
                kk = k0 + tl.arange(0, BK)
                c = tl.load(codes_ptr + e * stride_ce + rows[:, None] * stride_cr + kk[None, :],
                            mask=rmask[:, None], other=0)
                sb = k0 // 32 + tl.arange(0, BK // 32)
                sc = tl.load(scale_ptr + e * stride_se + rows[:, None] * stride_sr + sb[None, :],
                             mask=rmask[:, None], other=127).to(tl.float32)
                w = tl.reshape(_e4m3_h(c), (BR, BK // 32, 32))
                x = tl.reshape(tl.load(xrow + kk).to(tl.float32), (BK // 32, 32))
                acc += tl.sum(tl.sum(w * x[None, :, :], axis=2) * tl.exp2(sc - 119.0), axis=1)   # 2^8 folded
    elif NVFP4:
        fac = tl.load(fac_ptr + e)
        for k0 in range(0, K, BK):
            lo, hi = _nvfp4_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se,
                                 stride_sr, fac, BR, BK, BITS)
            j = k0 + 2 * tl.arange(0, BK // 2)
            xe = tl.reshape(tl.load(xrow + j).to(tl.float32), (BK // 16, 8))
            xo = tl.reshape(tl.load(xrow + j + 1).to(tl.float32), (BK // 16, 8))
            acc += tl.sum(tl.sum(lo * xe[None, :, :] + hi * xo[None, :, :], axis=2), axis=1)
    else:
        for k0 in range(0, K, BK):
            w = _mxfp8_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se, stride_sr,
                            BR, BK)
            x = tl.reshape(tl.load(xrow + k0 + tl.arange(0, BK)).to(tl.float32), (BK // 32, 32))
            acc += tl.sum(tl.sum(w * x[None, :, :], axis=2), axis=1)
    tl.store(out_ptr + p * ROWS + rows, acc, mask=rmask)


@triton.jit
def _dequant(codes_ptr, scale_ptr, fac_ptr, ei_ptr, out_ptr, ROWS, K,
             stride_ce, stride_cr, stride_se, stride_sr,
             NVFP4: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr):
    p = tl.program_id(0)
    rb = tl.program_id(1)
    e = tl.load(ei_ptr + p).to(tl.int64)
    rows = rb * BR + tl.arange(0, BR)
    rmask = rows < ROWS
    base = out_ptr + p.to(tl.int64) * ROWS * K + rows[:, None] * K
    if NVFP4:
        fac = tl.load(fac_ptr + e)
        for k0 in range(0, K, BK):
            lo, hi = _nvfp4_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se,
                                 stride_sr, fac, BR, BK)
            j = k0 + 2 * tl.arange(0, BK // 2)
            tl.store(base + j[None, :], tl.reshape(lo, (BR, BK // 2)).to(tl.bfloat16), mask=rmask[:, None])
            tl.store(base + j[None, :] + 1, tl.reshape(hi, (BR, BK // 2)).to(tl.bfloat16), mask=rmask[:, None])
    else:
        for k0 in range(0, K, BK):
            w = _mxfp8_tile(codes_ptr, scale_ptr, e, rows, rmask, k0, stride_ce, stride_cr, stride_se, stride_sr,
                            BR, BK)
            kk = k0 + tl.arange(0, BK)
            tl.store(base + kk[None, :], tl.reshape(w, (BR, BK)).to(tl.bfloat16), mask=rmask[:, None])


def _args(m):
    fac = m.factor if m.nvfp4 else m.codes  # dummy pointer for mxfp8
    assert m.cols % BK == 0
    return (m.codes, m.scale, fac)


import os  # noqa: E402

# INKLING_GEMV="nv_rows,nv_warps,mx_rows,mx_warps,bits" ; default = best from tests/sweep_gemv (2026-11-26)
_g = [int(v) for v in os.environ.get("INKLING_GEMV", "16,2,16,2,2").split(",")]
GEMV_CFG = {True: (_g[0], _g[1]), False: (_g[2], _g[3])}
GEMV_BITS = _g[4]          # 0: exp2 decode, 1: fp32-bit decode, 2: fp16-bit decode + per-block scale (fast)


GEMV_STAGES = int(os.environ.get("INKLING_GEMV_STAGES", "3"))   # Triton's default


def moe_gemv(m, x, x_idx, e_idx, BR=None, warps=None, bits=None, stages=None):
    """m: ExpertMatrix; x [N, K] bf16 contiguous; x_idx/e_idx int32 [P] -> fp32 [P, rows]."""
    br, wp = GEMV_CFG[m.nvfp4]
    BR, warps = BR or br, warps or wp
    bits = GEMV_BITS if bits is None else bits
    P = e_idx.shape[0]
    out = torch.empty(P, m.rows, dtype=torch.float32, device=x.device)
    codes, scale, fac = _args(m)
    grid = (P, triton.cdiv(m.rows, BR))
    with torch.cuda.device(x.device):
      _gemv[grid](codes, scale, fac, x, x_idx, e_idx, out, m.rows, m.cols,
                codes.stride(0), codes.stride(1), scale.stride(0), scale.stride(1),
                NVFP4=m.nvfp4, BR=BR, BK=BK, BITS=bits, num_warps=warps, num_stages=stages or GEMV_STAGES)
    return out


def dequant(m, e_idx, BR=32):
    n = e_idx.shape[0]
    out = torch.empty(n, m.rows, m.cols, dtype=torch.bfloat16, device=m.codes.device)
    codes, scale, fac = _args(m)
    grid = (n, triton.cdiv(m.rows, BR))
    with torch.cuda.device(m.codes.device):
      _dequant[grid](codes, scale, fac, e_idx, out, m.rows, m.cols,
                   codes.stride(0), codes.stride(1), scale.stride(0), scale.stride(1),
                   NVFP4=m.nvfp4, BR=BR, BK=BK, num_warps=4)
    return out
