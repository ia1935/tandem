"""Inkling 2 Mini forward: one slot's prefill chunk, or one decode token for each of several slots.

Follows transformers' modeling_inkling2_loop.py (the upstream reference) visit by visit.
"""
import math
import os

import torch
import torch.nn.functional as F

from .attention import attend, attend_decode
from .config import TextConfig
from .kv import State
from .weights import Weights

BF = torch.bfloat16
F32 = torch.float32


FUSE = {"on": False}     # set only while the decoder runs a decode step (see decode.py); prefill stays eager
DEC_ATTN = os.environ.get("INKLING_DECODE_ATTN", "torch") == "triton"   # one Triton kernel per visit, all slots


def fused(f):
    """torch.compile the tensor-only helper when INKLING_COMPILE=1 (decided at first call, so bench/serve env
    applies), only inside decode steps (FUSE["on"]). Shapes are fixed per slot count; helpers are shared by
    all visits, so each compiles a few times.
    INKLING_PREFILL_COMPILE=1 also compiles the prefill calls, separately and with dynamic shapes (the chunk
    length is symbolic, so new prompt lengths do not recompile; block-list lengths still specialize)."""
    state = {}

    def call(*a, **k):
        if "fn" not in state:
            if os.environ.get("INKLING_COMPILE", "0") == "1":
                from torch import _dynamo
                _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 256)
                _dynamo.config.accumulated_cache_size_limit = max(_dynamo.config.accumulated_cache_size_limit, 4096)
                state["fn"] = torch.compile(f, dynamic=False)
            else:
                state["fn"] = f
            pc = os.environ.get("INKLING_PREFILL_COMPILE", "0") == "1"
            state["pf"] = torch.compile(f, dynamic=True) if pc else f
        if not FUSE["on"]:
            return state["pf"](*a, **k)   # prefill: eager unless INKLING_PREFILL_COMPILE (dynamic shapes)
        return state["fn"](*a, **k)
    call.__wrapped__ = f
    call.__name__ = f.__name__
    return call


def rms0(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


@fused
def rmsnorm(x, w, eps):
    """weight * normalized, returned in x's dtype (bf16 in -> bf16, fp32 in -> fp32)."""
    return (w * rms0(x, eps).to(F32)).to(x.dtype) if x.dtype == BF else (w.float() * rms0(x, eps))


@fused
def l2clip(x, t):
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (t / (n + 1e-6)).clamp(max=1.0)


def softcap(x, c):
    return torch.tanh(x / c) * c


@fused
def depth_attn(blocks, x, queries):
    """blocks: list of [T,H]; x [T,H]; queries fp32 [nq,H] -> [T,nq,H] fp32."""
    S = torch.stack([b.float() for b in blocks] + [x.float()], dim=1)    # [T,n,H]
    S = rms0(S)
    logits = torch.einsum("tnh,qh->tqn", S, queries) * (S.shape[-1] ** -0.5)
    a = torch.softmax(logits, dim=-1)
    return torch.einsum("tqn,tnh->tqh", a, S)


@fused
def static_conv(x, w, tail):
    """Causal depthwise conv, tap 3 = current token. x [T,C] bf16, w [C,4] fp32, tail [C,3] fp32 (updated)."""
    xf = x.float()
    T = xf.shape[0]
    ctx = torch.cat([tail, xf.t()], dim=1)               # [C, T+3]
    out = F.conv1d(ctx[None], w[:, None, :], groups=w.shape[0])[0].t()   # [T, C]
    tail.copy_(ctx[:, -3:])
    return ((out + xf) / math.sqrt(5)).to(BF)


@fused
def dynamic_conv(x, dyn_in, w_proj, static_w, tail, n_heads):
    """Global K/V conv: taps = static[lag] + per-token projection, lag 0 = current. x [T,C] bf16."""
    T, C = x.shape
    K = static_w.shape[0]
    dw = (dyn_in if w_proj is None else dyn_in @ w_proj.t()).float().view(T, n_heads, 1, K)
    weights = static_w.t().reshape(n_heads, C // n_heads, K) + dw            # [T, nh, hd, K]
    xf = x.float()
    ctx = torch.cat([tail, xf.t()], dim=1)                                    # [C, T+3]
    win = ctx.unfold(1, K, 1).flip(-1)                                         # [C, T, K] lag-indexed
    win = win.permute(1, 0, 2).reshape(T, n_heads, C // n_heads, K)
    out = (win * weights).sum(-1).reshape(T, C)
    tail.copy_(ctx[:, -3:])
    return ((out + xf) / math.sqrt(2 * K + 1)).to(BF)


@fused
def static_conv_v(x, w, tail):
    """static_conv without touching the tail; also returns ctx [C, T+3] (tail after n tokens = ctx[:, n:n+3])."""
    xf = x.float()
    ctx = torch.cat([tail, xf.t()], dim=1)
    out = F.conv1d(ctx[None], w[:, None, :], groups=w.shape[0])[0].t()
    return ((out + xf) / math.sqrt(5)).to(BF), ctx


@fused
def dynamic_conv_v(x, dyn_in, w_proj, static_w, tail, n_heads):
    """dynamic_conv without touching the tail; also returns ctx [C, T+3]."""
    T, C = x.shape
    K = static_w.shape[0]
    dw = (dyn_in if w_proj is None else dyn_in @ w_proj.t()).float().view(T, n_heads, 1, K)
    weights = static_w.t().reshape(n_heads, C // n_heads, K) + dw
    xf = x.float()
    ctx = torch.cat([tail, xf.t()], dim=1)
    win = ctx.unfold(1, K, 1).flip(-1)
    win = win.permute(1, 0, 2).reshape(T, n_heads, C // n_heads, K)
    out = (win * weights).sum(-1).reshape(T, C)
    return ((out + xf) / math.sqrt(2 * K + 1)).to(BF), ctx


@fused
def static_conv_rows(x, w, tails, idx):
    """One token per row, each row its own slot: x [B,C] bf16, tails [S,C,3] (rows idx updated)."""
    xf = x.float()
    ctx = torch.cat([tails[idx], xf[:, :, None]], dim=2)                     # [B, C, 4]
    out = (ctx * w[None]).sum(-1)
    tails[idx] = ctx[:, :, 1:]
    return ((out + xf) / math.sqrt(5)).to(BF)


@fused
def dynamic_conv_rows(x, dyn_in, w_proj, static_w, tails, idx, n_heads):
    B, C = x.shape
    K = static_w.shape[0]
    dw = (dyn_in if w_proj is None else dyn_in @ w_proj.t()).float().view(B, n_heads, 1, K)
    weights = static_w.t().reshape(n_heads, C // n_heads, K) + dw
    xf = x.float()
    ctx = torch.cat([tails[idx], xf[:, :, None]], dim=2)                     # [B, C, 4], last = current
    win = ctx.flip(-1).view(B, n_heads, C // n_heads, K)                     # lag-indexed
    out = (win * weights).sum(-1).reshape(B, C)
    tails[idx] = ctx[:, :, 1:]
    return ((out + xf) / math.sqrt(2 * K + 1)).to(BF)


class Batch:
    """Either one slot with T consecutive tokens (prefill / single decode), or one token for each of B slots."""

    def __init__(self, slots, pos0s, counts, st=None, decode=False, graph=False, verify=0):
        self.slots, self.pos0s, self.counts = slots, pos0s, counts
        self.st, self.decode, self.graph = st, decode, graph
        # verify=T: T consecutive tokens of one slot (speculative verification) on the decode machinery. Nothing
        # in the slot's state is written: K/V go to kv_stash, conv inputs to tail_stash; spec.commit applies
        # the accepted prefix.
        self.verify = verify
        self.kv_stash, self.tail_stash = {}, []
        self.single = len(slots) == 1
        # INKLING_ROWS_CONV=1: one-slot decode takes the per-row conv helpers too (elementwise, fused)
        self.seq = self.single and not (decode and os.environ.get("INKLING_ROWS_CONV", "0") == "1")
        self.groups, r = [], 0
        for s, p, n in zip(slots, pos0s, counts):
            self.groups.append((s, r, r + n, p))
            r += n
        self.n = r
        self._dev = {}
        if decode:   # slot ids on every device, made eagerly (no host copies inside a graph capture)
            self._idx = {d: torch.tensor(slots, dtype=torch.long).to(d) for d in st.pos_dev}
            if verify:
                self._off = {d: torch.arange(verify, dtype=torch.long).to(d) for d in st.pos_dev}

    def on(self, dev):
        """(row positions [N], row slot ids [N]) on dev."""
        if self.decode:      # once per device and forward (graphs replay segments in order, so later ones reuse it)
            if dev not in self._dev:
                idx = self._idx[dev]
                pos = self.st.pos_dev[dev].index_select(0, idx)
                if self.verify:
                    pos = pos + self._off[dev]
                self._dev[dev] = (pos, idx)
            return self._dev[dev]
        if dev not in self._dev:
            pos = torch.cat([torch.arange(p, p + n) for _, p, n in zip(self.slots, self.pos0s, self.counts)])
            sl = torch.tensor([s for s, n in zip(self.slots, self.counts) for _ in range(n)])
            self._dev[dev] = (pos.to(dev), sl.to(dev))
        return self._dev[dev]


def message_gate(t, pre, h, m):
    fg = t.get(pre + "fg_weight")
    if fg is None:                       # forget and gain read the same input: one [2H, r] matmul
        fw, gw = t[pre + "forget_weight"], t[pre + "gain_weight"]
        fg = t[pre + "fg_weight"] = torch.cat([fw, gw]).contiguous()
        t[pre + "forget_weight"], t[pre + "gain_weight"] = fg[:fw.shape[0]], fg[fw.shape[0]:]   # views, no copy
    return _mgate(h, m, t[pre + "down_weight"], fg)


@fused
def _mgate(h, m, down, fg):
    hf, mf = h.float(), m.float()
    z = torch.cat([rms0(hf), rms0(mf)], dim=-1).to(BF)
    d = (z @ down.t()).float()
    f, g = torch.tanh(d @ fg.t()).chunk(2, dim=-1)
    return (1 - f) * hf + g * mf


@fused
def moe_route(u, gate_w, gate_b, k: int, scale: float):
    s = torch.sigmoid(u.float() @ gate_w.t())
    idx = torch.topk(s + gate_b, k, dim=-1, sorted=False).indices
    wts = s.gather(1, idx)
    return idx, wts / (wts.sum(-1, keepdim=True) + 1e-20) * scale


@fused
def moe_act(gu, gcap: float, ucap: float):
    gu = gu.to(BF)
    g, up = gu[:, 0::2].float(), gu[:, 1::2].float()
    return (softcap(g, gcap) * torch.sigmoid(g) * softcap(up, ucap)).to(BF)


@fused
def moe_combine(o, tok, wts, T: int, H: int):
    out = torch.zeros(T, H, dtype=F32, device=o.device)
    out.index_add_(0, tok, o.to(BF).float() * wts.flatten()[:, None])
    return out.to(BF)


@fused
def q_prep(q, qs, rel, rs, T: int, nh: int, hd: int, dr: int, qclip: float, rclip: float, tau):
    q = l2clip.__wrapped__(q.reshape(T, nh, hd).float() * qs.float(), qclip).to(BF)
    rel = l2clip.__wrapped__(rel.reshape(T, nh, dr).float() * rs.float(), rclip).to(BF)
    if tau is not None:
        q = (q.float() * tau).to(BF)
        rel = (rel.float() * tau).to(BF)
    return q, rel


@fused
def kv_post(k, v, T: int, nkv: int, hd: int, clip: float, eps: float):
    return l2clip.__wrapped__(k.view(T, nkv, hd), clip).to(BF), rms0(v.view(T, nkv, hd), eps).to(BF)


@fused
def attn_out(o, gate_x, wo, T: int, D: int):
    return (o.reshape(T, D).float() * torch.sigmoid(gate_x.float())).to(BF) @ wo.t()


@fused
def resid_add(r, z):
    return (r + z.float()).to(BF)


class Model:
    def __init__(self, cfg: TextConfig, w: Weights):
        self.cfg = cfg
        self.w = w

    # ---- pieces ----------------------------------------------------------------------------------
    def moe(self, L, u):
        cfg, lw = self.cfg, self.w.layers[L]
        t = lw.t
        T = u.shape[0]
        if T <= 16 and u.is_cuda:
            idx, wts = moe_route(u, t["mlp.gate.weight"], t["mlp.gate.bias"], cfg.top_k, cfg.route_scale)
            # decode / small batches: fused stored-format GEMV per (token, expert) pair
            from .kernels import moe_gemv
            e_idx = idx.flatten().to(torch.int32)
            tok = torch.arange(T, device=u.device, dtype=torch.int32).repeat_interleave(cfg.top_k)
            gu = moe_gemv(lw.w13, u.contiguous(), tok, e_idx)                         # [P, 2F] fp32
            act = moe_act(gu, cfg.gate_cap, cfg.up_cap).contiguous()
            pairs = torch.arange(e_idx.shape[0], device=u.device, dtype=torch.int32)
            o = moe_gemv(lw.w2, act, pairs, e_idx)                                    # [P, H] fp32
            return moe_combine(o, tok.long(), wts, T, cfg.hidden)
        logits = u.float() @ t["mlp.gate.weight"].t()
        s = torch.sigmoid(logits)
        idx = torch.topk(s + t["mlp.gate.bias"], cfg.top_k, dim=-1, sorted=False).indices
        wts = s.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
        out = torch.zeros(T, cfg.hidden, dtype=F32, device=u.device)
        if u.is_cuda and os.environ.get("INKLING_MOE_PREFILL", "loop") == "grouped":
            return self._moe_grouped(lw, u, idx, wts)
        flat = idx.flatten()
        order = torch.argsort(flat)
        counts = torch.bincount(flat, minlength=cfg.n_experts).tolist()
        tok_sorted = (order // cfg.top_k)
        w_sorted = wts.flatten()[order]
        hit = [e for e in range(cfg.n_experts) if counts[e]]
        offs = [0]
        for c in counts:
            offs.append(offs[-1] + c)
        G = 8
        for i in range(0, len(hit), G):
            grp = hit[i:i + G]
            ids = torch.tensor(grp, device=u.device)
            W13 = lw.w13.dequant(ids)
            W2 = lw.w2.dequant(ids)
            for j, e in enumerate(grp):
                a, b = offs[e], offs[e + 1]
                tk = tok_sorted[a:b]
                gu = u[tk] @ W13[j].t()
                g, up = gu[:, 0::2].float(), gu[:, 1::2].float()
                act = (softcap(g, cfg.gate_cap) * torch.sigmoid(g) * softcap(up, cfg.up_cap)).to(BF)
                o = act @ W2[j].t()
                out.index_add_(0, tk, o.float() * w_sorted[a:b, None])
        return out.to(BF)

    def _moe_grouped(self, lw, u, idx, wts):
        """Prefill MoE: two grouped GEMMs over pairs sorted by expert, weights decoded in-kernel."""
        from .moe_prefill import block_m, grouped_gemm, plan
        cfg = self.cfg
        BM = block_m(lw.w13.nvfp4)
        k = cfg.top_k
        pair_of_row, tile_e, R = plan(idx, cfg.n_experts, BM)
        valid = pair_of_row >= 0
        tok_of_row = torch.where(valid, pair_of_row // k, -1)
        act = grouped_gemm(lw.w13, u.contiguous(), tok_of_row, tile_e, BM, epi=1,
                           caps=(cfg.gate_cap, cfg.up_cap))                           # [R, F] bf16
        rows = torch.where(valid, torch.arange(R, device=u.device), -1)
        rw = torch.where(valid, wts.flatten()[pair_of_row.clamp(min=0)], 0.0).float().contiguous()
        out = torch.zeros(u.shape[0], cfg.hidden, dtype=F32, device=u.device)
        grouped_gemm(lw.w2, act, rows, tile_e, BM, epi=2, out=out, route_w=rw,
                     tok=tok_of_row.clamp(min=0).contiguous())
        return out.to(BF)

    def _conv(self, batch, x, w, tails):
        if batch.verify:
            s0 = batch.slots[0]
            out, ctx = static_conv_v(x, w, tails[s0])
            batch.tail_stash.append((tails, s0, ctx))
            return out
        if batch.seq:
            return static_conv(x, w, tails[batch.slots[0]])
        return static_conv_rows(x, w, tails, batch.on(x.device)[1])

    def attention(self, st, batch, visit, hq, hk, hv):
        cfg, t = self.cfg, self.w.layers[visit.layer].t
        T = hq.shape[0]
        nh, nkv, hd = cfg.n_heads, cfg.n_kv, cfg.head_dim
        pos, rows = batch.on(hq.device)
        nq, nr = nh * hd, nh * cfg.d_rel
        dw_k = dw_v = None
        if "attn.stack_q" not in t:                              # unstacked weights (INKLING_STACK=0)
            q, gate_x = hq @ t["attn.wq_du.weight"].t(), hq @ t["attn.gate_attn.weight"].t()
            rel, sink = hq @ t["attn.wr_du.weight"].t(), hq @ t["attn.attn_sink_proj.weight"].t()
            k, v = hk @ t["attn.wk_dv.weight"].t(), hv @ t["attn.wv_dv.weight"].t()
            if visit.is_global:
                dw_k = hk @ t["attn.k_sconv.weight_proj"].t()
                dw_v = hv @ t["attn.v_sconv.weight_proj"].t()
        elif not visit.is_global and hk is hq and hv is hq:     # one GEMV for every projection
            y = hq @ t["attn.stack_all"].t()
            q, gate_x, rel, sink, k, v = y.split([nq, nq, nr, nh, nkv * hd, nkv * hd], dim=-1)
        else:
            y = hq @ t["attn.stack_q"].t()
            q, gate_x, rel, sink = y.split([nq, nq, nr, nh], dim=-1)
            if visit.is_global:
                yk = hk @ t["attn.stack_k"].t()
                yv = hv @ t["attn.stack_v"].t()
                k, dw_k = yk.split([nkv * hd, yk.shape[-1] - nkv * hd], dim=-1)
                v, dw_v = yv.split([nkv * hd, yv.shape[-1] - nkv * hd], dim=-1)
            else:
                k = hk @ t["attn.wk_dv.weight"].t()
                v = hv @ t["attn.wv_dv.weight"].t()
        tau = cfg.tau(pos)[:, None, None] if visit.is_global else None
        q, rel = q_prep(q, t["attn.q_l2_clip.scale"], rel, t["attn.rel_l2_clip.scale"], T, nh, hd, cfg.d_rel,
                        cfg.qk_clip, cfg.rel_clip, tau)
        rel_logits = rel @ t["attn.rel_logits_proj.proj"]                     # [T, nh, ext] bf16
        k, v = k.contiguous(), v.contiguous()
        tails = st.tails[visit.index]
        if visit.is_global:
            kp, vp = "attn.k_sconv.", "attn.v_sconv."
            if batch.verify:
                s0 = batch.slots[0]
                k, ck = dynamic_conv_v(k, dw_k, None, t[kp + "static_w"], tails["k"][s0], nkv)
                v, cv = dynamic_conv_v(v, dw_v, None, t[vp + "static_w"], tails["v"][s0], nkv)
                batch.tail_stash += [(tails["k"], s0, ck), (tails["v"], s0, cv)]
            elif batch.seq:
                s0 = batch.slots[0]
                k = dynamic_conv(k, dw_k, None, t[kp + "static_w"], tails["k"][s0], nkv)
                v = dynamic_conv(v, dw_v, None, t[vp + "static_w"], tails["v"][s0], nkv)
            else:
                k = dynamic_conv_rows(k, dw_k, None, t[kp + "static_w"], tails["k"], rows, nkv)
                v = dynamic_conv_rows(v, dw_v, None, t[vp + "static_w"], tails["v"], rows, nkv)
        else:
            k = self._conv(batch, k, t["attn.k_sconv.weight"], tails["k"])
            v = self._conv(batch, v, t["attn.v_sconv.weight"], tails["v"])
        k, v = kv_post(k, v, T, nkv, hd, cfg.qk_clip, cfg.eps)
        if batch.verify:
            from .decode_attn import attend_verify
            batch.kv_stash[visit.index] = (k, v)
            o = attend_verify(cfg, st, visit, rows, pos, q, k, v, rel_logits, sink)
            return attn_out(o, gate_x, t["attn.wo_ud.weight"], T, nh * hd)
        if batch.decode and DEC_ATTN and not getattr(st, "decode_any_host", False):
            from .decode_attn import attend_decode_batched
            o = attend_decode_batched(cfg, st, visit, rows, pos, q, k, v, rel_logits, sink)
            return attn_out(o, gate_x, t["attn.wo_ud.weight"], T, nh * hd)
        if batch.decode:
            outs = [attend_decode(cfg, st, s, visit, q[i], k[i], v[i], rel_logits[i], sink[i], pos[i],
                                  None if batch.graph else st.pos[s])[None]
                    for i, s in enumerate(batch.slots)]
        else:
            outs = [attend(cfg, st, s, visit, q[a:b], k[a:b], v[a:b], rel_logits[a:b], sink[a:b], p0)
                    for s, a, b, p0 in batch.groups]
        o = outs[0] if len(outs) == 1 else torch.cat(outs, 0)                  # [T, nh, hd] bf16
        return attn_out(o, gate_x, t["attn.wo_ud.weight"], T, nh * hd)

    def visit(self, st, batch, v, x, B, messages):
        cfg, t = self.cfg, self.w.layers[v.layer].t
        L = v.layer
        resid = x
        core = cfg.core_start <= L < cfg.core_end
        ci = L - cfg.core_start
        if v.is_global:
            if L == 0:
                aq = ak = av = x
            else:
                a = depth_attn(B, x, t["attn_query"])
                aq, ak, av = a[:, 0], a[:, 1], a[:, 2]
            if messages is not None:
                aq = message_gate(t, "controllers.attn.", aq, messages[:, 0])
                ak = message_gate(t, "controllers.k.", ak, messages[:, 1])
                av = message_gate(t, "controllers.v.", av, messages[:, 2])
            hq = rmsnorm(aq, t["q_input_norm.weight"], cfg.eps).to(BF)
            hk = rmsnorm(ak, t["k_input_norm.weight"], cfg.eps).to(BF)
            hv = rmsnorm(av, t["v_input_norm.weight"], cfg.eps).to(BF)
        else:
            a = x if L == 0 else depth_attn(B, x, t["attn_query"])[:, 0]
            nw = t["attn_norm.weight"]
            if messages is None:
                hq = hk = hv = rmsnorm(a, nw, cfg.eps).to(BF)
            else:
                hq = rmsnorm(message_gate(t, "controllers.attn.", a, messages[:, 0]), nw, cfg.eps).to(BF)
                hk = rmsnorm(message_gate(t, "controllers.k.", a, messages[:, 1]), nw, cfg.eps).to(BF)
                hv = rmsnorm(message_gate(t, "controllers.v.", a, messages[:, 2]), nw, cfg.eps).to(BF)
        y = self.attention(st, batch, v, hq, hk, hv)
        y = self._conv(batch, y, t["attn_sconv.weight"], st.tails[v.index]["pa"]).float()
        if v.is_boundary:
            Bl = B + [resid]
            r = y
        else:
            Bl = B
            r = resid.float() + y
        u = depth_attn(Bl, r, t["mlp_query"])[:, 0]
        if messages is not None:
            u = message_gate(t, "controllers.mlp.", u, messages[:, 3])
        u = rmsnorm(u, t["mlp_norm.weight"], cfg.eps).to(BF)
        z = self.moe(L, u)
        z = self._conv(batch, z, t["mlp_sconv.weight"], st.tails[v.index]["pm"])
        return resid_add(r, z)

    # ---- full forward ----------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, st: State, s: int, ids: torch.Tensor, logits_last: int = 1):
        """Tokens `ids` (1-D cpu long) for slot s at its current position -> capped logits [logits_last, Vu]."""
        T = ids.shape[0]
        st.reserve(s, st.pos[s] + T)
        out = self._run(st, Batch([s], [st.pos[s]], [T]), ids, logits_last)
        st.pos[s] += T
        return out

    def _decoder_for(self, st):
        from .decode import Decoder
        if getattr(self, "_decoder", None) is None or self._decoder.st is not st:
            self._decoder = Decoder(self, st, graphs=getattr(self, "enable_graphs", False))
        return self._decoder

    @torch.no_grad()
    def decode(self, st: State, slots, tokens):
        """One token per slot -> capped logits [len(slots), Vu]."""
        return self._decoder_for(st).step(list(slots), tokens)

    def norm_embed(self, x):
        return rmsnorm(x, self.w.embed_norm, self.cfg.eps)

    def final_hidden(self, x, B):
        h = depth_attn(B, x, self.w.final_query)[:, 0]
        return rmsnorm(h, self.w.final_norm, self.cfg.eps).to(BF)

    def head(self, x, B, h=None):
        h = self.final_hidden(x, B) if h is None else h
        if getattr(self, "capture", None) is not None:     # drafter features: final-norm output
            self.capture[len(self.cfg.visits)] = h
        return softcap((h @ self.w.unembed.t()).float(), self.cfg.logit_cap)

    def _run(self, st, batch, ids, logits_last):
        cfg, w = self.cfg, self.w
        dev0 = w.head_device
        x = self.norm_embed(w.embed[ids].to(dev0))
        B = []

        def to(dev):
            nonlocal x, B
            if x.device != dev:
                x = x.to(dev)
                B = [b.to(dev) for b in B]

        pre_x = pre_B = None
        prev_x = prev_bank = None
        n_pre_blocks = 0
        for v in cfg.visits:
            dev = w.layers[v.layer].device
            if v.layer == cfg.core_start:
                if v.pass_idx == 0:
                    pre_x, pre_B = x, list(B)
                    n_pre_blocks = len(B)
                else:
                    prev_x, prev_bank = x, B[n_pre_blocks + 1:]
                    x, B = pre_x, list(pre_B)
            to(dev)
            if getattr(self, "capture", None) is not None and v.index in self.capture_at:
                self.capture[v.index] = x                    # drafter features: AttnRes partial entering v
            messages = None
            if v.pass_idx > 0:
                q = w.msg_q_by_dev[dev][v.layer - cfg.core_start]           # [4, H]
                messages = depth_attn([b.to(dev) for b in prev_bank], prev_x.to(dev), q)
            nx = self.visit(st, batch, v, x, B, messages)
            if getattr(self, "trace", None) is not None:
                self.trace.append(nx)
            if v.is_boundary:
                B = B + [x]
            x = nx
        to(dev0)
        if getattr(self, "capture", None) is not None:      # features of every row, logits of the last ones
            h = self.final_hidden(x, B)
            out = self.head(None, None, h if logits_last is None else h[-logits_last:])
            self.capture[len(cfg.visits)] = h
            return out
        if logits_last is not None:
            x = x[-logits_last:]
            B = [b[-logits_last:] for b in B]
        return self.head(x, B)
