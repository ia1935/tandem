# inkling-engine

Custom inference engine for Inkling 2 Mini on the 2x RTX 3060 PC. Design: DESIGN.md.

## Workflow
- Write code on the Mac (this repo). Deploy to the PC with `scripts/deploy.sh`; run/test there.
- Commit often: one small commit per working step, push to origin/main after each.
- Never commit checkpoints, weights, logs, or tokens.

## PC (GPU box; ssh host in `$INKLING_HOST`)
- Allowed only inside `~/inkling/`: `engine/` = deployed code (overwritten by deploy), `ckpt/` = checkpoint, `runs/` = logs/bench output.
- Nothing outside `~/inkling/`. Do not touch llama-swap config until milestone 4.
- Python env: `~/inkling/.venv` from uv-managed CPython 3.13 in `~/inkling/python` (system 3.14 has no headers, so Triton can't build). Recreate with `UV_PYTHON_INSTALL_DIR=~/inkling/python uv venv -p 3.13 .venv`, then `uv pip install torch --index-url https://download.pytorch.org/whl/cu130` plus `safetensors tokenizers jinja2 numpy transformers`.
- Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA ids match nvidia-smi (cuda:1 = x16 slot, cuda:0 = chipset x4).

## Tests
- Mac: `.venv/bin/python -m tests.test_vs_hf` (tiny random model vs transformers, every visit within the bf16 floor) and `tests/check_sensitivity.py` (deliberate bugs must fail it).
- PC: `python -m tests.test_dequant`, `python -m tests.test_kernels` (real checkpoint tensors).
- PC end to end: `python -m scripts.generate --prompt "..."`.
