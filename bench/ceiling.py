"""Theoretical ceilings for this engine on this box, from the checkpoint's real tensor sizes + bench/hw.py numbers.

  python -m bench.ceiling [--bw 330] [--tflops 50] [--host-bw 40]
"""
import argparse
import json
import os
import struct

CK = os.path.expanduser("~/inkling/ckpt/model-00001-of-00001.safetensors")
SZ = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw", type=float, default=330.0)       # GB/s per GPU, measured copy
    ap.add_argument("--tflops", type=float, default=50.0)    # bf16 GEMM, measured
    ap.add_argument("--host-bw", type=float, default=40.0)   # host RAM read, measured
    a = ap.parse_args()
    f = open(CK, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)

    def nbytes(k):
        v = h[k]
        x = SZ[v["dtype"]]
        for d in v["shape"]:
            x *= d
        return x

    # passes per layer: core layers 6-17 run 3 times
    passes = {L: (3 if 6 <= L < 18 else 1) for L in range(24)}
    expert = dense = ctrl = 0.0
    for k in h:
        if not k.startswith("model.llm.layers."):
            continue
        L = int(k.split(".")[3])
        b = nbytes(k)
        if ".mlp.experts." in k:
            if k.endswith("_weight") or k.endswith("_weight_scale"):
                expert += b * passes[L] * 8 / 128          # top-8 of 128 per visit
        elif ".controllers." in k:
            ctrl += b * 2                                    # only passes 2 and 3
        else:
            dense += b * passes[L]
    head = 200058 * 2304 * 2
    per_tok = expert + dense + ctrl + head
    G = 1e9
    print(f"bytes read per decode token (c1, short context):")
    print(f"  routed experts {expert / G:.3f} GB | dense (attn, router, convs, norms) {dense / G:.3f} GB | "
          f"message gates {ctrl / G:.3f} GB | LM head {head / G:.3f} GB | total {per_tok / G:.3f} GB")
    # the two GPUs run one after another for a token (layer split), so the times add
    c1 = a.bw * G / per_tok
    print(f"c1 decode ceiling at {a.bw:.0f} GB/s: {c1:.1f} tok/s ({per_tok / (a.bw * G) * 1e3:.1f} ms/token)")
    for N in (2, 4):
        union = 1 - (1 - 8 / 128) ** N
        b = dense + ctrl + head + expert * (union * 128 / 8)
        print(f"c{N} aggregate ceiling: {N * a.bw * G / b:.1f} tok/s ({b / G:.2f} GB/step)")
    kv_tok = 8 * 2 * 8 * 128 * 2
    kv8 = 8 * 2 * (8 * 128 + 8 * 4)
    print(f"global KV per token: bf16 {kv_tok / 1024:.1f} KiB, int8+scales {kv8 / 1024:.1f} KiB "
          f"-> 2M pool {2e6 * kv8 / 2**30:.1f} GiB int8, {2e6 * kv_tok / 2**30:.1f} GiB bf16")
    for ctx in (32_768, 262_144, 1_048_576):
        t_host = ctx * kv8 / (a.host_bw * G)
        print(f"decode at {ctx // 1024}K host context: + {t_host * 1e3:.0f} ms/token for KV reads "
              f"-> c1 ceiling {1 / (per_tok / (a.bw * G) + t_host):.2f} tok/s")
    # prefill: 2 x active params per token + attention
    flops_lin = 2 * (dense / 2 + (expert / 1) * 1.8)
    print(f"prefill linear FLOPs/token ~ {flops_lin / 1e9:.1f} GFLOP; practical ceiling (50% of {a.tflops:.0f} "
          f"TFLOPS, GPUs in series): {0.5 * a.tflops * 1e12 / flops_lin:.0f} tok/s at short context")
    for L in (65_536, 1_048_576):
        attn = 4 * 8 * 24 * 128 * (L / 2)
        print(f"  mean over a {L // 1024}K prompt: {0.5 * a.tflops * 1e12 / (flops_lin + attn):.0f} tok/s")


if __name__ == "__main__":
    main()
