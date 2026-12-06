# Tandem

Inkling 2 Mini on two RTX 3060s, with a 2M-token KV pool in host RAM.

Tandem is a custom inference engine for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a
consumer box: two 12 GB GPUs, 62 GB of DDR4. It serves the original checkpoint (NVFP4 and MXFP8 expert weights, no
GGUF conversion) through an OpenAI-compatible API, with up to 4 concurrent streams sharing one KV pool of 2,000,000
tokens.

Stock engines keep all live KV in VRAM, which caps this box at roughly 100K tokens. Tandem keeps VRAM for weights
and a small GPU window per stream, and holds the long-context part of the KV cache in pinned host RAM as int8.

## The target

- **Model:** Inkling 2 Mini, a looped MoE: 24 layers, 128 experts with top-8 routing, sliding-window attention
  on 20 layers and global attention on layers 5, 11, 17 and 23. Checkpoint and config: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
- **Hardware:** 2x RTX 3060 12 GB (sm_86), Ryzen 5 5600, 62 GB DDR4, one x16 and one chipset x4 PCIe slot.
- **Served as:** `POST /v1/chat/completions` (streaming, tool calls, `reasoning_content`), 4 slots, one shared
  2M-token host pool, up to 1M tokens per request.

## Results

Measured on the box above, greedy decoding, median of repeated runs. Full method and history in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

| Metric | Result | Practical ceiling |
|---|---:|---:|
| Decode, 1 stream, short context | 35.8 tok/s (46-47 on code and agent prompts with `--spec`) | 60 |
| Decode, 2 streams, aggregate | 57.2 tok/s | 92 |
| Decode, 4 streams, aggregate | 82.9 tok/s | 128 |
| Decode, 1 stream at 24K / 32K / 64K context | 26.0 / 23.5 / 16.9 tok/s | 33 at 32K |
| Prefill, 2K / 16K / 32K prompt | 1136 / 1032 / 988 tok/s | ~2,700 |
| Passkey recall, 273K-token prompt | pass (861 s) | - |
| 4 concurrent 35K prompts, each with its own passkey | pass, pool freed afterwards | - |

Not measured yet: a full 1M-token request (prefill extrapolates to more than an hour) and decode above 256K.

## How it is done

- **Layer split across two GPUs, not tensor parallel.** Layers run on cuda:1 (x16) and cuda:0 (chipset x4), so only
  the 2304-wide hidden state crosses PCIe.
- **Only global KV leaves VRAM.** Sliding-window layers keep a ring buffer per stream on the GPU. Global layers keep a
  16K mirror per stream on the GPU and write every position to a paged int8 pool in pinned host RAM (about 16.5 KiB per
  token, so 2M tokens is 31.5 GiB).
- **Decode attention on the GPU for the window, on the CPU for the far context.** Triton kernels handle the GPU part
  for all slots in one launch per layer visit. AVX2 int8 C++ code reads the host pool. Both run inside CUDA graphs.
- **Expert weights stay in their stored format.** NVFP4 and MXFP8 are decoded inside the GEMV and grouped-GEMM kernels
  on sm_86, which has no native FP4 or FP8. Nothing is dequantized to bf16 in memory.
- **Prefill and scheduling.** Prompts run in chunks through FlexAttention and a grouped MoE kernel. A scheduler
  interleaves one prefill chunk with one decode step, and parked streams keep their state, so a follow-up turn
  reuses the prefix (TTFT 0.3-0.75 s on a 9.7K chat).
- **Optional speculative decoding** (`--spec`): a DSpark drafter proposes up to 4 tokens per step, and the target
  verifies them on the decode graphs. The adaptive draft length uses measured costs.

Design and the reasoning behind each choice: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [DESIGN.md](DESIGN.md).

## Quick start

You need the GPU box described above, Python 3.13, a CUDA 13.0 build of PyTorch, and the checkpoint on disk.

```bash
# 1. Checkpoint
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/inkling/ckpt

# 2. Python env (serve.sh expects it at ~/inkling/.venv)
UV_PYTHON_INSTALL_DIR=~/inkling/python uv venv -p 3.13 ~/inkling/.venv
uv pip install -p ~/inkling/.venv torch --index-url https://download.pytorch.org/whl/cu130
uv pip install -p ~/inkling/.venv safetensors tokenizers jinja2 numpy transformers

# 3. Serve (port 5902 by default)
bash scripts/serve.sh 5902

# 4. Ask it something
curl http://127.0.0.1:5902/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Why is the sky blue?"}],"max_tokens":256}'
```

The web UI (chat plus a live monitor) is at `http://127.0.0.1:5902/`. Flags, the llama-swap entry and the monitoring
endpoints are in [docs/SERVING.md](docs/SERVING.md).

## Documentation

| Document | What is in it |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the engine works: layer split, KV pool, kernels, scheduler, prefix reuse, speculative decoding. Code map. |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Benchmarks, ceilings, long-context numbers, correctness gates, how the numbers were measured. |
| [docs/SERVING.md](docs/SERVING.md) | Running the server, all flags, the API, llama-swap, monitoring. |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Repo layout, the Mac-to-PC workflow, tests, the hill-climb method, contributing. |
| [DESIGN.md](DESIGN.md) | Original design and milestones. |
| [bench/THEORY.md](bench/THEORY.md) | Bandwidth ceilings and the arithmetic behind them. |
| [bench/PLAN.md](bench/PLAN.md) | Dated log of every optimisation: what was tried, the numbers, what was accepted or rejected. |

## Status and limits

- Verified: HF parity within the bf16 noise floor, OpenAI compatibility (15/15 against the official client), chat,
  streaming, tool calls, prefix reuse, OOM recovery under multi-turn load.
- Not supported: `n > 1`, image input, `logprobs`, forced `tool_choice`. Thinking is always on; `reasoning_effort` controls it.
- Tuned for this box. The layer split, the GPU window and the pool size are set for 2x 12 GB and 62 GB of RAM.
  Other hardware needs its own settings and measurements.
- Speed at long context is bounded by DDR4 bandwidth (about 40 GB/s). No software change removes that limit here.

## License

MIT. See [LICENSE](LICENSE).
