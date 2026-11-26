"""Inkling 2 Mini forward over one sequence: prefill chunks or single-token decode.

Follows transformers' modeling_inkling2_loop.py (the upstream reference) visit by visit.
"""
import math

import torch
import torch.nn.functional as F

from .attention import attend
from .config import TextConfig
from .kv import SeqState
from .weights import Weights

BF = torch.bfloat16
F32 = torch.float32


def rms0(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


def rmsnorm(x, w, eps):
    """weight * normalized, returned in x's dtype (bf16 in -> bf16, fp32 in -> fp32)."""
    return (w * rms0(x, eps).to(F32)).to(x.dtype) if x.dtype == BF else (w.float() * rms0(x, eps))


def l2clip(x, t):
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (t / (n + 1e-6)).clamp(max=1.0)


def softcap(x, c):
    return torch.tanh(x / c) * c


def depth_attn(blocks, x, queries):
    """blocks: list of [T,H]; x [T,H]; queries fp32 [nq,H] -> [T,nq,H] fp32."""
    S = torch.stack([b.float() for b in blocks] + [x.float()], dim=1)    # [T,n,H]
    S = rms0(S)
    logits = torch.einsum("tnh,qh->tqn", S, queries) * (S.shape[-1] ** -0.5)
    a = torch.softmax(logits, dim=-1)
    return torch.einsum("tqn,tnh->tqh", a, S)


def static_conv(x, w, tail):
    """Causal depthwise conv, tap 3 = current token. x [T,C] bf16, w [C,4] fp32, tail [C,3] fp32 (updated)."""
    xf = x.float()
    T = xf.shape[0]
    ctx = torch.cat([tail, xf.t()], dim=1)               # [C, T+3]
    out = F.conv1d(ctx[None], w[:, None, :], groups=w.shape[0])[0].t()   # [T, C]
    tail.copy_(ctx[:, -3:])
    return ((out + xf) / math.sqrt(5)).to(BF)


def dynamic_conv(x, dyn_in, w_proj, static_w, tail, n_heads):
    """Global K/V conv: taps = static[lag] + per-token projection, lag 0 = current. x [T,C] bf16."""
    T, C = x.shape
    K = static_w.shape[0]
    dw = (dyn_in @ w_proj.t()).float().view(T, n_heads, 1, K)
    weights = static_w.t().reshape(n_heads, C // n_heads, K) + dw            # [T, nh, hd, K]
    xf = x.float()
    ctx = torch.cat([tail, xf.t()], dim=1)                                    # [C, T+3]
    win = ctx.unfold(1, K, 1).flip(-1)                                         # [C, T, K] lag-indexed
    win = win.permute(1, 0, 2).reshape(T, n_heads, C // n_heads, K)
    out = (win * weights).sum(-1).reshape(T, C)
    tail.copy_(ctx[:, -3:])
    return ((out + xf) / math.sqrt(2 * K + 1)).to(BF)


def message_gate(t, pre, h, m):
    hf, mf = h.float(), m.float()
    z = torch.cat([rms0(hf), rms0(mf)], dim=-1).to(BF)
    d = (z @ t[pre + "down_weight"].t()).float()
    f = torch.tanh(d @ t[pre + "forget_weight"].t())
    g = torch.tanh(d @ t[pre + "gain_weight"].t())
    return (1 - f) * hf + g * mf


class Model:
    def __init__(self, cfg: TextConfig, w: Weights):
        self.cfg = cfg
        self.w = w

    # ---- pieces ----------------------------------------------------------------------------------
    def moe(self, L, u):
        cfg, lw = self.cfg, self.w.layers[L]
        t = lw.t
        T = u.shape[0]
        logits = u.float() @ t["mlp.gate.weight"].t()
        s = torch.sigmoid(logits)
        idx = torch.topk(s + t["mlp.gate.bias"], cfg.top_k, dim=-1, sorted=False).indices
        wts = s.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
        out = torch.zeros(T, cfg.hidden, dtype=F32, device=u.device)
        if T <= 16 and u.is_cuda:
            # decode / small batches: fused stored-format GEMV per (token, expert) pair
            from .kernels import moe_gemv
            e_idx = idx.flatten().to(torch.int32)
            tok = torch.arange(T, device=u.device, dtype=torch.int32).repeat_interleave(cfg.top_k)
            gu = moe_gemv(lw.w13, u.contiguous(), tok, e_idx).to(BF)                 # [P, 2F]
            g, up = gu[:, 0::2].float(), gu[:, 1::2].float()
            act = (softcap(g, cfg.gate_cap) * torch.sigmoid(g) * softcap(up, cfg.up_cap)).to(BF)
            pairs = torch.arange(e_idx.shape[0], device=u.device, dtype=torch.int32)
            o = moe_gemv(lw.w2, act.contiguous(), pairs, e_idx).to(BF)               # [P, H]
            out.index_add_(0, tok.long(), o.float() * wts.flatten()[:, None])
            return out.to(BF)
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

    def attention(self, seq, visit, hq, hk, hv, pos0):
        cfg, t = self.cfg, self.w.layers[visit.layer].t
        T = hq.shape[0]
        nh, nkv, hd = cfg.n_heads, cfg.n_kv, cfg.head_dim
        pos = torch.arange(pos0, pos0 + T, device=hq.device)
        q = (hq @ t["attn.wq_du.weight"].t()).view(T, nh, hd)
        q = l2clip(q.float() * t["attn.q_l2_clip.scale"].float(), cfg.qk_clip).to(BF)
        rel = (hq @ t["attn.wr_du.weight"].t()).view(T, nh, cfg.d_rel)
        rel = l2clip(rel.float() * t["attn.rel_l2_clip.scale"].float(), cfg.rel_clip).to(BF)
        if visit.is_global:
            tau = cfg.tau(pos)[:, None, None]
            q = (q.float() * tau).to(BF)
            rel = (rel.float() * tau).to(BF)
        rel_logits = rel @ t["attn.rel_logits_proj.proj"]                     # [T, nh, ext] bf16
        sink = hq @ t["attn.attn_sink_proj.weight"].t()                        # [T, nh]
        k = hk @ t["attn.wk_dv.weight"].t()
        v = hv @ t["attn.wv_dv.weight"].t()
        tails = seq.tails[visit.index]
        if visit.is_global:
            k = dynamic_conv(k, hk, t["attn.k_sconv.weight_proj"], t["attn.k_sconv.static_w"], tails["k"], nkv)
            v = dynamic_conv(v, hv, t["attn.v_sconv.weight_proj"], t["attn.v_sconv.static_w"], tails["v"], nkv)
        else:
            k = static_conv(k, t["attn.k_sconv.weight"], tails["k"])
            v = static_conv(v, t["attn.v_sconv.weight"], tails["v"])
        k = l2clip(k.view(T, nkv, hd), cfg.qk_clip).to(BF)
        v = rms0(v.view(T, nkv, hd), cfg.eps).to(BF)
        o = attend(cfg, seq, visit, q, k, v, rel_logits, sink, pos0)           # [T, nh, hd] bf16
        gate = torch.sigmoid((hq @ t["attn.gate_attn.weight"].t()).float())
        o = (o.reshape(T, nh * hd).float() * gate).to(BF)
        return o @ t["attn.wo_ud.weight"].t()

    def visit(self, seq, v, x, B, messages, pos0):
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
        y = self.attention(seq, v, hq, hk, hv, pos0)
        y = static_conv(y, t["attn_sconv.weight"], seq.tails[v.index]["pa"]).float()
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
        z = static_conv(z, t["mlp_sconv.weight"], seq.tails[v.index]["pm"])
        return (r + z.float()).to(BF)

    # ---- full forward ----------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, seq: SeqState, ids: torch.Tensor, logits_last: int = 1):
        """Run tokens `ids` (1-D cpu long) at positions seq.pos.. ; returns capped fp32 logits [n, Vu]."""
        cfg, w = self.cfg, self.w
        T = ids.shape[0]
        pos0 = seq.pos
        seq.reserve(pos0 + T)
        dev0 = w.head_device
        x = w.embed[ids].to(dev0)
        x = rmsnorm(x, w.embed_norm, cfg.eps)
        B = []

        def to(dev):
            nonlocal x, B
            if x.device != dev:
                x = x.to(dev)
                B = [b.to(dev) for b in B]

        visits = cfg.visits
        i = 0
        pre_x = pre_B = None
        prev_x = prev_bank = None
        n_pre_blocks = 0
        while i < len(visits):
            v = visits[i]
            dev = w.layers[v.layer].device
            if v.layer == cfg.core_start:
                if v.pass_idx == 0:
                    pre_x, pre_B = x, list(B)
                    n_pre_blocks = len(B)
                else:
                    prev_x, prev_bank = x, B[n_pre_blocks + 1:]
                    x, B = pre_x, list(pre_B)
            to(dev)
            messages = None
            if v.pass_idx > 0:
                ci = v.layer - cfg.core_start
                q = w.msg_q_by_dev[dev][ci]                   # [4, H]
                messages = depth_attn([b.to(dev) for b in prev_bank], prev_x.to(dev), q)
            nx = self.visit(seq, v, x, B, messages, pos0)
            if getattr(self, "trace", None) is not None:
                self.trace.append(nx)
            if v.is_boundary:
                B = B + [x]
            x = nx
            i += 1
        to(dev0)
        xs = x[-logits_last:]
        Bs = [b[-logits_last:] for b in B]
        h = depth_attn(Bs, xs, w.final_query)[:, 0]
        h = rmsnorm(h, w.final_norm, cfg.eps).to(BF)
        logits = (h @ w.unembed.t()).float()
        seq.pos += T
        return softcap(logits, cfg.logit_cap)
