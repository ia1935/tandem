"""Compare the engine against transformers' Inkling2Loop reference on a tiny random model (CPU).

Exercises: prefill chunks, token-by-token decode, local rings, global far/near split, the GPU-mirror
vs host-page tiers, log scaling, loop passes and messages.

  .venv/bin/python -m tests.test_vs_hf
"""
import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig  # noqa: E402

from inkling.config import TextConfig  # noqa: E402
from inkling.kv import HostKVPool, State  # noqa: E402
from inkling.model import Model  # noqa: E402
from inkling.weights import LayerWeights, Weights, stack_attention  # noqa: E402

BF, F32 = torch.bfloat16, torch.float32
KEEP_FP32 = ("e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution", "post_mlp_convolution",
             "sconv.conv1d", "attention_input", "mlp_input", "final_input", "message_input",
             "message_gate_proj", "forget_gate_proj")


class Dense:
    """Stands in for ExpertMatrix with plain bf16 rows."""

    def __init__(self, w):
        self.w = w

    def dequant(self, ids):
        return self.w.index_select(0, ids)


def build_hf(seed=0):
    torch.manual_seed(seed)
    hc = Inkling2LoopTextConfig(
        hidden_size=64, num_attention_heads=6, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=6, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=8, log_scaling_n_floor=4,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=4,
        vocab_size=128, unpadded_vocab_size=120, loop_gate_rank=8, pad_token_id=0,
    )
    hc._attn_implementation = "eager"
    m = Inkling2LoopForCausalLM(hc).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and n.endswith("weight") or n.endswith(".scale"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "query" in n:
                p.normal_(0, 1.0)
            elif "static_weight" in n or "relative_position_bias.proj" in n:
                p.normal_(0, 0.4)
            elif "e_score_correction_bias" in n:
                p.normal_(0, 0.1)
            elif p.dim() >= 2:
                p.normal_(0, 1 / math.sqrt(p.shape[-1]))
            else:
                p.normal_(0, 0.5)
        for b in m.buffers():
            if b.dtype.is_floating_point:
                b.normal_(0, 0.1)
    # bf16 everywhere, fp32 where the reference keeps fp32 (values bf16-rounded, like the checkpoint)
    m = m.to(BF)
    for n, mod in m.named_modules():
        if any(k in n for k in KEEP_FP32) or n.endswith("mlp.gate"):
            mod.to(F32)
    return hc, m


def to_engine(hc, m, dev):
    cfg = TextConfig(
        hidden=hc.hidden_size, n_layers=hc.num_hidden_layers, n_heads=hc.num_attention_heads,
        n_kv=hc.num_key_value_heads, head_dim=hc.head_dim, d_rel=hc.d_rel, rel_extent=hc.rel_extent,
        window=hc.sliding_window_size,
        local_layers=[i for i, t in enumerate(hc.layer_types) if t == "hybrid_sliding"],
        qk_clip=hc.qk_l2_clip_threshold, rel_clip=hc.rel_l2_clip_threshold, log_alpha=hc.log_scaling_alpha,
        log_floor=hc.log_scaling_n_floor, conv_k=hc.conv_kernel_size, n_experts=hc.n_routed_experts,
        top_k=hc.num_experts_per_tok, ffn=hc.moe_intermediate_size, route_scale=hc.route_scale,
        gate_cap=hc.mlp_gate_softcap, up_cap=hc.mlp_up_softcap, logit_cap=hc.final_logit_softcapping,
        block=hc.n_layers_per_attn_res_block, core_start=hc.loop_layer_index_start,
        core_end=hc.loop_layer_index_end, passes=hc.loop_num_passes, gate_rank=hc.loop_gate_rank,
        vocab=hc.vocab_size, vocab_out=hc.unpadded_vocab_size, eps=hc.rms_norm_eps, eos=-1,
    ).build_visits()
    sd = {k: v.detach() for k, v in m.state_dict().items()}
    ren = {
        "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
        "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
        "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
        "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
        "self_attn.k_proj.sconv.conv1d.weight": "attn.k_sconv.weight",
        "self_attn.v_proj.sconv.conv1d.weight": "attn.v_sconv.weight",
        "self_attn.k_proj.sconv.static_weight": "attn.k_sconv.static_w",
        "self_attn.v_proj.sconv.static_weight": "attn.v_sconv.static_w",
        "self_attn.k_proj.sconv.weight_proj.weight": "attn.k_sconv.weight_proj",
        "self_attn.v_proj.sconv.weight_proj.weight": "attn.v_sconv.weight_proj",
        "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
        "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
        "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
        "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
        "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
        "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
        "input_layernorm.weight": "attn_norm.weight",
        "q_input_layernorm.weight": "q_input_norm.weight",
        "k_input_layernorm.weight": "k_input_norm.weight",
        "v_input_layernorm.weight": "v_input_norm.weight",
        "post_attention_layernorm.weight": "mlp_norm.weight",
        "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
        "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
        "mlp.gate.weight": "mlp.gate.weight",
        "mlp.gate.e_score_correction_bias": "mlp.gate.bias",
    }
    for g, c in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
        ren[f"{g}_message_gate.down_proj.weight"] = f"controllers.{c}.down_weight"
        ren[f"{g}_message_gate.forget_gate_proj.weight"] = f"controllers.{c}.forget_weight"
        ren[f"{g}_message_gate.message_gate_proj.weight"] = f"controllers.{c}.gain_weight"
    layers = []
    for L in range(cfg.n_layers):
        lw = LayerWeights(device=dev)
        pre = f"model.layers.{L}."
        for hk, ck in ren.items():
            if pre + hk in sd:
                x = sd[pre + hk]
                if ck.endswith("sconv.weight"):
                    x = x.float().view(x.shape[0], -1)
                elif ck.endswith("static_w") or ck.endswith("forget_weight") or ck.endswith("gain_weight") \
                        or ck == "mlp.gate.weight":
                    x = x.float()
                lw.t[ck] = x.to(dev).contiguous()
        stack_attention(lw.t, cfg.is_global(L))
        if L > 0:
            lw.t["attn_query"] = sd[pre + "attention_input.query"].float().view(-1, cfg.hidden)
        lw.t["mlp_query"] = sd[pre + "mlp_input.query"].float().view(1, cfg.hidden)
        gu = sd[pre + "mlp.experts.gate_up_proj"]          # [E, 2F, H] gate rows first
        E, F2, H = gu.shape
        inter = torch.stack([gu[:, : F2 // 2], gu[:, F2 // 2:]], dim=2).reshape(E, F2, H)   # even=gate odd=up
        lw.w13 = Dense(inter.to(BF))
        lw.w2 = Dense(sd[pre + "mlp.experts.down_proj"].to(BF))
        layers.append(lw)
    msg = sd["model.message_input.query"].float()
    w = Weights(
        embed=sd["model.embed_tokens.weight"].to(BF),
        embed_norm=sd["model.embed_tokens.embed_norm.weight"],
        final_norm=sd["model.norm.weight"],
        final_query=sd["model.final_input.query"].float().view(1, cfg.hidden),
        unembed=sd["lm_head.weight"].to(BF),
        msg_queries=msg, layers=layers, head_device=dev,
    )
    w.msg_q_by_dev[dev] = msg
    return cfg, w


def kl(p_logits, q_logits):
    p = torch.log_softmax(p_logits.float(), -1)
    q = torch.log_softmax(q_logits.float(), -1)
    return (p.exp() * (p - q)).sum(-1)


def hf_trace(m, ids):
    outs = []
    hs = [l.register_forward_hook(lambda mod, i, o: outs.append((o[0] if isinstance(o, tuple) else o)[0].float()))
          for l in m.model.layers]
    with torch.no_grad():
        logits = m(input_ids=ids[None], use_cache=False).logits[0].float()
    for h in hs:
        h.remove()
    return outs, logits


def make_engine(hc, m, gpu_ctx, page, kv="bf16", n_slots=2):
    cfg, w = to_engine(hc, m, torch.device("cpu"))
    pool = HostKVPool(sum(v.is_global for v in cfg.visits), 512, page=page, n_kv=cfg.n_kv, hd=cfg.head_dim,
                      dtype=kv, pin=False, log=lambda *_: None)
    return cfg, Model(cfg, w), State(cfg, w, pool, n_slots=n_slots, gpu_ctx=gpu_ctx)


def run(T=48, chunk=7, prefill=20, gpu_ctx=10, page=16, kv="bf16", verbose=False):
    """Every visit output and the logits vs transformers fp32, judged against transformers bf16's own floor."""
    hc, m = build_hf()
    ids = torch.randint(1, hc.unpadded_vocab_size, (T,))
    r16, l16 = hf_trace(m, ids)
    r32, l32 = hf_trace(copy.deepcopy(m).float(), ids)
    cfg, eng, st = make_engine(hc, m, gpu_ctx, page, kv)
    eng.trace = []
    s = st.acquire()
    outs = []
    for c in range(0, prefill, chunk):
        part = ids[c:min(c + chunk, prefill)]
        outs.append(eng.prefill(st, s, part, logits_last=part.shape[0]))
    for t in range(prefill, T):
        outs.append(eng.decode(st, [s], [int(ids[t])]))
    got = torch.cat(outs, 0)
    nv = len(cfg.visits)
    calls = len(eng.trace) // nv
    vis = [torch.cat([eng.trace[c * nv + i] for c in range(calls)], 0).float() for i in range(nv)]
    worst = 0.0
    for i in range(nv):
        e = (vis[i] - r32[i]).abs().max().item()
        f = (r16[i] - r32[i]).abs().max().item()
        worst = max(worst, e / (f + 1e-3))
        if verbose:
            print(f"   visit {i:2d} L{cfg.visits[i].layer:2d}: engine {e:.4f}  floor {f:.4f}")
    eng_kl, floor_kl = kl(l32, got).mean().item(), kl(l32, l16).mean().item()
    print(f"T={T} chunk={chunk} prefill={prefill} gpu_ctx={gpu_ctx} page={page} kv={kv}: "
          f"worst visit err/floor={worst:.2f}  logits KL engine={eng_kl:.2e} floor={floor_kl:.2e}")
    return worst <= 2.0 and eng_kl <= 3 * floor_kl + 1e-6


def run_multi(lens=(40, 33, 45), prefills=(12, 5, 20), chunk=6, gpu_ctx=10, page=8):
    """Several slots: interleaved prefills, then batched decode across slots; each vs its own reference."""
    hc, m = build_hf()
    m32 = copy.deepcopy(m).float()
    seqs = [torch.randint(1, hc.unpadded_vocab_size, (n,)) for n in lens]
    refs = [hf_trace(m, x)[1] for x in seqs], [hf_trace(m32, x)[1] for x in seqs]
    cfg, eng, st = make_engine(hc, m, gpu_ctx, page, n_slots=len(lens))
    slots = [st.acquire() for _ in lens]
    outs = [[] for _ in lens]
    for c in range(0, max(prefills), chunk):          # interleave prefill chunks across slots
        for i, s in enumerate(slots):
            if c < prefills[i]:
                part = seqs[i][c:min(c + chunk, prefills[i])]
                outs[i].append(eng.prefill(st, s, part, logits_last=part.shape[0]))
    t = list(prefills)
    while any(t[i] < lens[i] for i in range(len(lens))):
        act = [i for i in range(len(lens)) if t[i] < lens[i]]
        lg = eng.decode(st, [slots[i] for i in act], [int(seqs[i][t[i]]) for i in act])
        for j, i in enumerate(act):
            outs[i].append(lg[j:j + 1])
            t[i] += 1
    ok = True
    for i in range(len(lens)):
        got = torch.cat(outs[i], 0)
        e, f = kl(refs[1][i], got).mean().item(), kl(refs[1][i], refs[0][i]).mean().item()
        print(f"multi slot {i}: len {lens[i]} prefill {prefills[i]}: logits KL engine={e:.2e} floor={f:.2e}")
        ok &= e <= 3 * f + 1e-6
    return ok


if __name__ == "__main__":
    res = [run(),
           run(T=40, chunk=40, prefill=40, gpu_ctx=0, page=8),     # one prefill, all host pages
           run(T=40, chunk=3, prefill=1, gpu_ctx=64, page=8),      # mostly decode, all GPU mirror
           run_multi()]
    print("int8 host KV (informational):")
    run(T=48, chunk=7, prefill=20, gpu_ctx=0, page=8, kv="int8")
    print("PASS" if all(res) else "FAIL")
    sys.exit(0 if all(res) else 1)
