"""DSpark draft for speculative decoding (`mtp.safetensors`), ported from vLLM's inkling2/nvidia/dspark.py.

One draft step: a block [anchor, mask x 7] at positions p..p+7 runs through 3 dense layers that attend,
non-causally, to the block itself and to context K/V made from target features; then a recurrent Markov head
turns the 7 mask outputs into 7 draft tokens left to right (greedy here; verification keeps the output exact).

Target features per committed position: the AttnRes partial entering visits 5, 23, 41 and the final-norm
output (cfg target_layer_ids [5, 23, 41, 48]). Each draft layer mixes the 4 taps (softmax(fuse_weight) row),
RMSNorms them (dflare_norm), projects to K/V (k_proj_ctx / v_proj_ctx, k_norm_ctx, RoPE) and stores them by
position in a per-slot ring of `ctx` positions (labels mark which position a ring slot holds). Local draft
layers read the 1024 + 8 positions before the block end; the global one everything still in the ring (an
approximation past `ctx`: it only lowers acceptance).

Layers run on `dev` (the second GPU, which has more free memory); base logits and the Markov head run on the
head device, next to the target's LM head.
"""
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

BF = torch.bfloat16
F32 = torch.float32


def rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(BF)


def rope(x, pos, inv_freq):
    """neox RoPE in fp32 on x [T, H, D] (bf16 out); pos [T] long."""
    ang = pos.float()[:, None] * inv_freq[None, :]                     # [T, D/2]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    xf = x.float()
    h = xf.shape[-1] // 2
    x1, x2 = xf[..., :h], xf[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(BF)


def rb(x):
    return x.to(BF).float()


class Drafter:
    def __init__(self, ckpt, cfg, weights, dev, n_slots, ctx=4096, log=print):
        raw = json.load(open(os.path.join(ckpt, "config.json")))["mtp_config"]
        self.cfg, self.w, self.dev = cfg, weights, dev
        self.hd_dev = weights.head_device
        self.H, self.nh, self.nkv, self.hd = raw["hidden_size"], raw["num_attention_heads"], \
            raw["num_key_value_heads"], raw["head_dim"]
        self.eps = raw["rms_norm_eps"]
        self.block = raw["block_size"]                       # 8: anchor + 7 masks
        self.n_spec = self.block - 1
        self.taps = raw["target_layer_ids"]                  # [5, 23, 41, 48]; 48 = final-norm output
        self.local = set(raw["local_layer_ids"])
        self.window = raw["sliding_window_size"]
        self.rank = raw["markov_rank"]
        self.n_layers = raw["num_hidden_layers"]
        self.ctx = ctx
        f = safe_open(os.path.join(ckpt, "mtp.safetensors"), framework="pt", device="cpu")
        g = lambda n, d=dev: f.get_tensor(n).to(d).contiguous()  # noqa: E731
        self.layers = []
        for i in range(self.n_layers):
            p = f"layers.{i}."
            a = p + "self_attn."
            self.layers.append({
                "in_norm": g(p + "input_layernorm.weight"), "post_norm": g(p + "post_attention_layernorm.weight"),
                "dflare": g(p + "dflare_norm.weight"),
                "qkv": torch.cat([g(a + "q_proj.weight"), g(a + "k_proj.weight"), g(a + "v_proj.weight")]),
                "kv_ctx": torch.cat([g(a + "k_proj_ctx.weight"), g(a + "v_proj_ctx.weight")]),
                "o": g(a + "o_proj.weight"), "q_norm": g(a + "q_norm.weight"), "k_norm": g(a + "k_norm.weight"),
                "k_norm_ctx": g(a + "k_norm_ctx.weight"),
                "gate_up": torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]),
                "down": g(p + "mlp.down_proj.weight"),
            })
        self.norm = g("norm.weight")
        self.mask_embed = g("mask_embed")
        self.alpha = torch.softmax(g("fuse_weight").float(), -1)         # [n_layers + 1, taps]
        hd = self.hd_dev
        self.alpha_h = self.alpha.to(hd)
        m = "markov_head."
        self.mk_norm = g(m + "dflare_norm.weight", hd)
        self.w1 = g(m + "markov_w1.weight", hd)                           # [V, r]
        self.rnn_w = g(m + "rnn_proj.weight", hd)                         # [3r, 2r + 2H]
        self.rnn_b = g(m + "rnn_proj.bias", hd).float()
        self.rnn_wf = self.rnn_w.float()
        hw, hb = g(m + "hidden_out.weight", hd).double(), g(m + "hidden_out.bias", hd).double()
        # Draft vocabulary (INKLING_DRAFT_VOCAB, default all: pruning to the first 64K ids cut acceptance 2.47 -> 1.61): the first N token ids (the tokenizer's ids are
        # roughly frequency ranked) plus every special token above them. A smaller head makes base logits and
        # the Markov bias cheaper; tokens outside it are never drafted (verification keeps the output exact).
        U = weights.unembed                                              # [Vu, H] bf16 on the head device
        N = min(int(os.environ.get("INKLING_DRAFT_VOCAB", "1000000")), U.shape[0])
        tok = json.load(open(os.path.join(ckpt, "tokenizer.json")))
        special = sorted(t["id"] for t in tok.get("added_tokens", []) if N <= t["id"] < U.shape[0])
        self.vocab_n = N
        self.U_head = U[:N]                                             # view, no copy
        self.U_spec = U[special].contiguous()
        self.spec_ids = torch.tensor(special, dtype=torch.long, device=hd)
        rows = torch.cat([torch.arange(N, device=hd), self.spec_ids])
        self.fold_w = torch.empty(rows.numel(), self.rank, dtype=BF, device=hd)
        self.fold_b = torch.empty(rows.numel(), dtype=BF, device=hd)
        for r0 in range(0, rows.numel(), 8192):
            u = U[rows[r0:r0 + 8192]].double()
            self.fold_w[r0:r0 + 8192] = (u @ hw).to(BF)
            self.fold_b[r0:r0 + 8192] = (u @ hb).to(BF)
        self.logit_cap = cfg.logit_cap
        theta = raw.get("rope_theta", 1e6)
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, self.hd, 2, device=dev).float() / self.hd))
        S = n_slots
        self.K = [torch.zeros(S, self.nkv, ctx, self.hd, dtype=BF, device=dev) for _ in range(self.n_layers)]
        self.V = [torch.zeros(S, self.nkv, ctx, self.hd, dtype=BF, device=dev) for _ in range(self.n_layers)]
        self.lab = torch.full((S, ctx), -1, dtype=torch.long, device=dev)  # position held by each ring slot
        self.last_feat = torch.zeros(S, len(self.taps), self.H, dtype=BF, device=hd)
        nb = sum(t.numel() * t.element_size() for L in self.layers for t in L.values())
        log(f"drafter: {self.n_layers} layers {nb / 2**20:.0f} MiB on {dev}, ring {ctx} x {S} slots, "
            f"Markov fold {self.fold_w.numel() * 2 / 2**20:.0f} MiB on {hd}")

    # ---- context ------------------------------------------------------------------------------------------
    def mix(self, feats, row, w):
        """feats [T, taps, H] -> RMSNorm(sum_t alpha[row, t] * feats[:, t]) bf16."""
        a = (self.alpha if feats.device == self.dev else self.alpha_h)[row]
        return rms((feats.float() * a[None, :, None]).sum(1), w, self.eps)

    def store_context(self, s, feats, pos0):
        """Committed positions pos0.. of slot s: feats [T, taps, H] (any device) -> ring K/V of every layer."""
        T = feats.shape[0]
        self.last_feat[s] = feats[-1].to(self.hd_dev)
        n = min(T, self.ctx)
        feats = feats[T - n:].to(self.dev)
        pos = torch.arange(pos0 + T - n, pos0 + T, device=self.dev)
        self._write(s, pos, [self._ctx_kv(i, feats, pos) for i in range(self.n_layers)])

    def _ctx_kv(self, i, feats, pos):
        L = self.layers[i]
        x = self.mix(feats, i, L["dflare"])
        k, v = (x @ L["kv_ctx"].t()).split(self.nkv * self.hd, -1)
        k = rope(rms(k.reshape(-1, self.nkv, self.hd), L["k_norm_ctx"], self.eps), pos, self.inv_freq)
        return k, v.reshape(-1, self.nkv, self.hd)

    def _write(self, s, pos, kvs):
        idx = pos % self.ctx
        for i, (k, v) in enumerate(kvs):
            self.K[i][s][:, idx] = k.transpose(0, 1)
            self.V[i][s][:, idx] = v.transpose(0, 1)
        self.lab[s, idx] = pos

    def reset(self, s):
        self.lab[s].fill_(-1)

    # ---- one draft step -----------------------------------------------------------------------------------
    @torch.no_grad()
    def draft(self, s, anchor, p, k=None):
        """Anchor token at position p (not yet committed) -> k (<= 7) greedy draft tokens for p+1..p+k.
        Replayed from a CUDA graph per (slot, k) after the first call (INKLING_DRAFT_GRAPH=0: eager)."""
        k = k or self.n_spec
        if not hasattr(self, "_io"):
            self._io = {"emb": torch.zeros(1, self.H, dtype=BF, device=self.dev),
                        "tok": torch.zeros((), dtype=torch.long, device=self.hd_dev),
                        "pos": torch.zeros((), dtype=torch.long, device=self.dev)}
            self._embed_norm = self.w.embed_norm.to(self.dev)
            self._graphs, self._seen = {}, set()
        io = self._io
        io["emb"].copy_(self.w.embed[anchor][None], non_blocking=True)
        io["tok"].fill_(anchor)
        io["pos"].fill_(p)
        key = (s, k)
        if os.environ.get("INKLING_DRAFT_GRAPH", "1") == "1" and key in self._seen:
            if key not in self._graphs:
                self._graphs[key] = self._capture(s, k)
            ga, ha, hb, gb, out = self._graphs[key]
            with torch.cuda.device(self.dev):
                ga.replay()
            hb.copy_(ha, non_blocking=True)
            with torch.cuda.device(self.hd_dev):
                gb.replay()
        else:
            out = self._markov(self._backbone_block(s, k).to(self.hd_dev), io["tok"], s)
            self._seen.add(key)
        return out.tolist()

    def _capture(self, s, k):
        """Two graphs (one per GPU): backbone on dev, Markov head on the head device; h is copied between."""
        graphs = []
        for d, fn in ((self.dev, None), (self.hd_dev, None)):
            st_ = torch.cuda.Stream(device=d)
            st_.wait_stream(torch.cuda.current_stream(d))
            graphs.append((d, st_))
        ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.device(self.dev), torch.cuda.graph(ga, stream=graphs[0][1]):
            ha = self._backbone_block(s, k)
        hb = torch.empty(ha.shape, dtype=ha.dtype, device=self.hd_dev)
        with torch.cuda.device(self.hd_dev), torch.cuda.graph(gb, stream=graphs[1][1]):
            out = self._markov(hb, self._io["tok"], s)
        return ga, ha, hb, gb, out

    def _backbone_block(self, s, k):
        io = self._io
        a = rms(io["emb"], self._embed_norm, self.cfg.eps)                         # target's normalized embedding
        x = torch.cat([a, self.mask_embed[None].expand(self.n_spec, -1)], 0)       # [8, H]
        pos = io["pos"] + torch.arange(self.block, device=self.dev)
        return self._backbone(s, x, pos)[1:k + 1]

    def _backbone(self, s, x, pos):
        res = None
        end = pos[-1] + 1
        for i, L in enumerate(self.layers):
            if res is None:
                res, x = x, rms(x, L["in_norm"], self.eps)
            else:
                sm = res.float() + x.float()
                res = sm.to(BF)
                x = rms(sm, L["in_norm"], self.eps)
            x = self._attn(i, L, s, x, pos, end)
            sm = res.float() + x.float()
            res = sm.to(BF)
            x = rms(sm, L["post_norm"], self.eps)
            gu = (x @ L["gate_up"].t()).float()
            g, u = gu.chunk(2, -1)
            x = (F.silu(g) * u).to(BF) @ L["down"].t()
        sm = res.float() + x.float()
        return rms(sm, self.norm, self.eps)

    def _attn(self, i, L, s, x, pos, end):
        T, nh, nkv, hd = x.shape[0], self.nh, self.nkv, self.hd
        q, k, v = (x @ L["qkv"].t()).split([nh * hd, nkv * hd, nkv * hd], -1)
        q = rope(rms(q.reshape(T, nh, hd), L["q_norm"], self.eps), pos, self.inv_freq)
        k = rope(rms(k.reshape(T, nkv, hd), L["k_norm"], self.eps), pos, self.inv_freq)
        v = v.reshape(T, nkv, hd)
        self._write_layer(i, s, pos, k, v)
        lab = self.lab[s]
        lo = end - (self.window + self.block) if i in self.local else end - self.ctx
        ok = (lab >= 0) & (lab < end) & (lab >= lo)                               # [ctx]
        rep = nh // nkv
        qg = q.view(T, nkv, rep, hd).permute(1, 2, 0, 3).reshape(nkv, rep * T, hd)
        lg = torch.matmul(qg, self.K[i][s].transpose(1, 2)).float() * hd ** -0.5   # [nkv, rep*T, ctx]
        lg = lg.masked_fill(~ok[None, None], float("-inf"))
        o = torch.matmul(torch.softmax(lg, -1).to(BF), self.V[i][s])               # [nkv, rep*T, hd]
        o = o.view(nkv, rep, T, hd).permute(2, 0, 1, 3).reshape(T, nh * hd)
        return o @ L["o"].t()

    def _write_layer(self, i, s, pos, k, v):
        idx = pos % self.ctx
        self.K[i][s][:, idx] = k.transpose(0, 1)
        self.V[i][s][:, idx] = v.transpose(0, 1)
        if i == 0:
            self.lab[s, idx] = pos

    def _markov(self, h, anchor, s):
        """h [7, H] bf16 (head device) -> 7 draft token ids."""
        r = self.rank
        f_rnn = self.mix(self.last_feat[s][None], -1, self.mk_norm)[0]             # [H]
        base = torch.cat([h @ self.U_head.t(), h @ self.U_spec.t()], -1)           # [k, N + specials] bf16
        inp = torch.cat([h, f_rnn[None].expand_as(h)], -1)                          # [7, 2H]
        ctx = inp.float() @ self.rnn_wf[:, 2 * r:].t() + self.rnn_b                  # [7, 3r] fp32
        state = torch.zeros(r, dtype=BF, device=h.device)
        prev = anchor
        out = []
        for i in range(h.shape[0]):
            inputs = torch.cat([state, self.w1.index_select(0, prev.view(1))[0]], -1)
            raw = ctx[i] + inputs.float() @ self.rnn_wf[:, :2 * r].t()
            gate, cand, o = rb(raw[:r]), rb(raw[r:2 * r]), rb(raw[2 * r:])
            gate = rb(torch.sigmoid(gate))
            cand = rb(torch.tanh(cand))
            state = (rb(gate * state.float()) + rb(rb(1.0 - gate) * cand)).to(BF)
            latent = torch.tanh(o).to(BF)
            bias = torch.addmm(self.fold_b, latent[None], self.fold_w.t())[0]          # bf16 [V]
            logits = torch.tanh(rb(base[i].float() + bias.float()) / self.logit_cap) * self.logit_cap
            j = logits.argmax()
            if self.spec_ids.numel():
                sj = self.spec_ids.index_select(0, (j - self.vocab_n).clamp(0, self.spec_ids.numel() - 1).view(1))[0]
                prev = torch.where(j < self.vocab_n, j, sj)
            else:
                prev = j
            out.append(prev)
        return torch.stack(out)
