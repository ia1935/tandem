"""Load the original checkpoint onto two GPUs (layer split) plus host memory (token embedding)."""
import os
import time
from dataclasses import dataclass, field

import torch
from safetensors import safe_open

from .config import TextConfig
from .quant import ExpertMatrix

P = "model.llm."
BF = torch.bfloat16
F32 = torch.float32


@dataclass
class LayerWeights:
    device: torch.device
    t: dict = field(default_factory=dict)       # name -> tensor
    w13: ExpertMatrix = None
    w2: ExpertMatrix = None


@dataclass
class Weights:
    embed: torch.Tensor          # host bf16 [V, H]
    embed_norm: torch.Tensor     # head device
    final_norm: torch.Tensor
    final_query: torch.Tensor    # fp32 [1, H]
    unembed: torch.Tensor        # bf16 [Vu, H] on head device
    msg_queries: torch.Tensor    # fp32 [n_core, 4, H] (Q, K, V, FFN), on every device via dict
    layers: list
    head_device: torch.device
    msg_q_by_dev: dict = field(default_factory=dict)


STACK_Q = ("attn.wq_du.weight", "attn.gate_attn.weight", "attn.wr_du.weight", "attn.attn_sink_proj.weight")


def stack_attention(t, is_global):
    """Projections that read the same input become one matrix (bigger GEMVs); the old names become views."""
    def stack(new, names):
        big = torch.cat([t[n] for n in names], 0).contiguous()
        r = 0
        for n in names:
            k = t[n].shape[0]
            t[n] = big[r:r + k]
            r += k
        t[new] = big
    if is_global:
        stack("attn.stack_q", STACK_Q)
        stack("attn.stack_k", ("attn.wk_dv.weight", "attn.k_sconv.weight_proj"))
        stack("attn.stack_v", ("attn.wv_dv.weight", "attn.v_sconv.weight_proj"))
    else:
        stack("attn.stack_all", STACK_Q + ("attn.wk_dv.weight", "attn.wv_dv.weight"))
        t["attn.stack_q"] = t["attn.stack_all"][: sum(t[n].shape[0] for n in STACK_Q)]


def layer_device(cfg: TextConfig, layer: int, devs, split: int):
    return devs[0] if layer < split else devs[1]


def load_weights(ckpt: str, cfg: TextConfig, devs, split: int = 13, log=print) -> Weights:
    t0 = time.time()
    path = f"{ckpt}/model-00001-of-00001.safetensors"
    f = safe_open(path, framework="pt", device="cpu")
    keys = set(f.keys())

    def get(name, dev=None, dtype=None):
        x = f.get_tensor(P + name)
        if dtype is not None:
            x = x.to(dtype)
        return x.to(dev) if dev is not None else x

    head = devs[0]
    layers = []
    for L in range(cfg.n_layers):
        dev = layer_device(cfg, L, devs, split)
        lw = LayerWeights(device=dev)
        pre = f"layers.{L}."
        for k in sorted(keys):
            if not k.startswith(P + pre) or ".mlp.experts." in k:
                continue
            name = k[len(P + pre):]
            x = f.get_tensor(k)
            # fp32 where the reference computes in fp32
            if (name.endswith("sconv.weight") or name.endswith("static_w") or name == "mlp.gate.weight"
                    or name.endswith("forget_weight") or name.endswith("gain_weight") or x.dtype == F32):
                x = x.to(F32)
            if name.endswith("sconv.weight"):
                x = x.view(x.shape[0], -1)  # [C, 4], tap 3 = current token
            lw.t[name] = x.to(dev).contiguous()
        if os.environ.get("INKLING_STACK", "1") == "1":
            stack_attention(lw.t, cfg.is_global(L))
        # depth-attention queries: attn_queries.N belongs to layer N+1, mlp_queries.N to layer N
        if L > 0:
            q = get(f"attn_res.attn_queries.{L - 1}", dev, F32)
            lw.t["attn_query"] = q.view(-1, cfg.hidden)
        lw.t["mlp_query"] = get(f"attn_res.mlp_queries.{L}", dev, F32).view(1, cfg.hidden)
        e = pre + "mlp.experts."
        for wname in ("w13", "w2"):
            codes = get(e + f"{wname}_weight", dev)
            scale = get(e + f"{wname}_weight_scale", dev)
            if P + e + f"{wname}_weight_amax" in keys:
                m = ExpertMatrix(codes, scale, get(e + f"{wname}_weight_amax", dev),
                                 get(e + f"{wname}_weight_outer_scale_denominator", dev))
            else:
                m = ExpertMatrix(codes, scale)
            setattr(lw, wname, m)
        layers.append(lw)
        log(f"layer {L:2d} -> {dev}  ({time.time() - t0:.0f}s)")

    # cross-pass message queries: [2n, H] (query, mlp) pairs and [2n, H] (key, value) pairs
    qm = get("middle_cycle_cross_pass_queries", None, F32).unflatten(0, (-1, 2))
    kv = get("middle_cycle_cross_pass_kv_queries", None, F32).unflatten(0, (-1, 2))
    msg = torch.cat([qm[:, :1], kv, qm[:, 1:]], dim=1).contiguous()  # [n_core, 4, H]

    w = Weights(
        embed=get("embed.weight"),
        embed_norm=get("embed_norm.weight", head),
        final_norm=get("norm.weight", head),
        final_query=get("attn_res.output_query", head, F32).view(1, cfg.hidden),
        unembed=f.get_tensor(P + "unembed.weight")[: cfg.vocab_out].to(head).contiguous(),
        msg_queries=msg,
        layers=layers,
        head_device=head,
    )
    for d in devs:
        w.msg_q_by_dev[d] = msg.to(d)
    for d in devs:
        log(f"{d}: allocated {torch.cuda.memory_allocated(d) / 2**30:.2f} GiB")
    log(f"loaded in {time.time() - t0:.0f}s")
    return w
