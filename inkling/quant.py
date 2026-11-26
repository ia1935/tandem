"""NVFP4 / MXFP8 expert weights as stored in the checkpoint, dequantized on the fly per expert.

NVFP4 (layers 0-19): codes uint8 [E, rows, K/2] (even element in the low nibble), E4M3 scale per 16
values [E, rows, K/16], per-expert factor amax[e] / outer_scale_denominator.
MXFP8 (layers 20-23): E4M3 codes [E, rows, K], UE8M0 scale per 32 values [E, rows, K/32].
w13 rows interleave gate (even) and up (odd); w2 is [H, F].
All fp8 bytes are kept as uint8 and decoded through 256-entry tables (works on any GPU arch).
"""
import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_LUTS = {}


def luts(device):
    if device not in _LUTS:
        v = torch.tensor(E2M1, dtype=torch.float32)
        b = torch.arange(256)
        fp4_pair = torch.stack((v[b & 0xF], v[b >> 4]), dim=-1).contiguous()          # [256, 2]
        e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()   # [256]
        e4m3 = torch.nan_to_num(e4m3, nan=0.0)
        ue8m0 = torch.exp2(torch.arange(256, dtype=torch.float32) - 127)
        _LUTS[device] = tuple(t.to(device) for t in (fp4_pair, e4m3, ue8m0))
    return _LUTS[device]


def as_u8(t):
    return t.view(torch.uint8) if t.dtype != torch.uint8 else t


class ExpertMatrix:
    """One stacked expert matrix (w13 or w2) of one layer, kept in its stored format on a device."""

    def __init__(self, codes, scale, amax=None, denom=None):
        self.codes = as_u8(codes).contiguous()
        self.scale = as_u8(scale).contiguous()
        self.nvfp4 = amax is not None
        self.factor = (amax.float() / denom.float()).contiguous() if self.nvfp4 else None
        self.rows = codes.shape[1]
        self.cols = codes.shape[2] * 2 if self.nvfp4 else codes.shape[2]

    def dequant(self, experts: torch.Tensor) -> torch.Tensor:
        """bf16 [n, rows, cols] for the given expert ids (1-D long tensor on the same device)."""
        if self.codes.is_cuda:
            from .kernels import dequant
            return dequant(self, experts.to(torch.int32))
        fp4_pair, e4m3, ue8m0 = luts(self.codes.device)
        codes = self.codes.index_select(0, experts).long()
        scale = self.scale.index_select(0, experts).long()
        n = codes.shape[0]
        if self.nvfp4:
            vals = fp4_pair[codes].view(n, self.rows, -1, 16)
            vals = vals * e4m3[scale][..., None]
            vals = vals * self.factor.index_select(0, experts)[:, None, None, None]
        else:
            vals = e4m3[codes].view(n, self.rows, -1, 32)
            vals = vals * ue8m0[scale][..., None]
        return vals.view(n, self.rows, self.cols).to(torch.bfloat16)

    def nbytes(self):
        return self.codes.numel() + self.scale.numel()
