# Tandem

Custom inference engine for Inkling 2 Mini on the 2x RTX 3060 PC. Design: DESIGN.md.

## Workflow
- Write code on the Mac (this repo). Deploy to the PC with `scripts/deploy.sh`; run/test there.
- Never commit to main. main is protected on GitHub (PR only, no force-push or delete). Work on a branch (`git switch -c <name>`), commit small steps, push the branch, open a PR, merge it.
- Enable the local guard once per clone: `git config core.hooksPath .githooks`. It blocks commits to main and staged personal data (email addresses, Tailscale IPs, `/home/` or `/Users/` paths).
- Never add personal data: use the GitHub noreply email (`176711053+ia1935@users.noreply.github.com`), and placeholders for hosts and paths.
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
