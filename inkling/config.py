"""Model config for Inkling 2 Mini (text backbone), read from the checkpoint's config.json."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Visit:
    index: int        # execution order 0..47
    layer: int        # physical layer
    pass_idx: int     # 0 for prelude/coda and first core pass, 1..2 later passes
    is_global: bool
    is_boundary: bool


@dataclass
class TextConfig:
    hidden: int
    n_layers: int
    n_heads: int
    n_kv: int
    head_dim: int
    d_rel: int
    rel_extent: int
    window: int
    local_layers: list
    qk_clip: float
    rel_clip: float
    log_alpha: float
    log_floor: int
    conv_k: int
    n_experts: int
    top_k: int
    ffn: int
    route_scale: float
    gate_cap: float
    up_cap: float
    logit_cap: float
    block: int
    core_start: int
    core_end: int
    passes: int
    gate_rank: int
    vocab: int
    vocab_out: int
    eps: float
    eos: int
    visits: list = field(default_factory=list)

    def is_global(self, layer):
        return layer not in self.local_layers

    def build_visits(self):
        order = []
        order += [(l, 0) for l in range(0, self.core_start)]
        for p in range(self.passes):
            order += [(l, p) for l in range(self.core_start, self.core_end)]
        order += [(l, 0) for l in range(self.core_end, self.n_layers)]
        self.visits = [
            Visit(i, l, p, self.is_global(l), l % self.block == 0) for i, (l, p) in enumerate(order)
        ]
        return self

    def tau(self, pos):
        """Log scaling factor for global attention at absolute position(s)."""
        import torch
        return 1.0 + self.log_alpha * torch.log(((pos + 1).float() / self.log_floor).clamp(min=1.0))


def load_config(ckpt: str) -> TextConfig:
    raw = json.loads((Path(ckpt) / "config.json").read_text())
    t = raw["text_config"]
    lc = t["loop_config"]
    cfg = TextConfig(
        hidden=t["hidden_size"], n_layers=t["num_hidden_layers"], n_heads=t["num_attention_heads"],
        n_kv=t["num_key_value_heads"], head_dim=t["head_dim"], d_rel=t["d_rel"], rel_extent=t["rel_extent"],
        window=t["sliding_window_size"], local_layers=list(t["local_layer_ids"]),
        qk_clip=t["qk_l2_clip_threshold"], rel_clip=t["rel_l2_clip_threshold"],
        log_alpha=t["log_scaling_alpha"], log_floor=t["log_scaling_n_floor"], conv_k=t["sconv_kernel_size"],
        n_experts=t["n_routed_experts"], top_k=t["num_experts_per_tok"], ffn=t["intermediate_size"],
        route_scale=t["route_scale"], gate_cap=t["mlp_gate_softcap"], up_cap=t["mlp_up_softcap"],
        logit_cap=t["final_logit_softcapping"], block=t["n_layers_per_attn_res_block"],
        core_start=lc["core_start"], core_end=lc["core_end"], passes=lc["num_passes"], gate_rank=lc["gate_rank"],
        vocab=t["vocab_size"], vocab_out=t["unpadded_vocab_size"], eps=t["rms_norm_eps"],
        eos=raw.get("eos_token_id", 200006),
    )
    assert cfg.window == cfg.rel_extent == 1024
    assert math.isclose(cfg.qk_clip, math.sqrt(512), rel_tol=1e-6)
    return cfg.build_visits()
