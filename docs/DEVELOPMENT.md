# Development

## Layout

```
inkling/         the engine: model, kernels, KV, scheduler, server
scripts/         serve.sh (start the server), generate.py (one-off generation), deploy.sh (sync to the GPU box)
tests/           correctness tests and sweeps (see below)
bench/           benchmark harness, configs, ledger, theory, plan
docs/            these pages
DESIGN.md        design and milestones
```

## Where things run

Code is written on a Mac and run on the GPU box. The box is an Ubuntu machine with two RTX 3060s, and it is not
reachable from outside your network unless you set that up yourself.

- `scripts/deploy.sh` copies the repo to `~/inkling/engine` on the box. It needs `INKLING_HOST` set to the box's SSH
  host.
- On the box, the engine uses `~/inkling/` only:
  - `engine/`: the deployed code, overwritten on each deploy
  - `ckpt/`: the checkpoint
  - `runs/`: logs and benchmark output
  - `.venv/`: the Python environment (Python 3.13 from uv; the system Python has no headers, so Triton cannot build)
  - `cache/`: compile caches

Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` when running on the box, so CUDA ids match `nvidia-smi`: cuda:1 is the x16 slot and
cuda:0 is the chipset x4 slot.

## Tests

Mac (no GPU needed):

```bash
.venv/bin/python -m tests.test_vs_hf          # tiny random model vs transformers, within the bf16 floor
.venv/bin/python tests/check_sensitivity.py   # deliberate bugs must fail the checks
```

GPU box (real checkpoint tensors):

```bash
python -m tests.test_dequant                  # expert format decode vs reference
python -m tests.test_kernels                  # GEMV and grouped GEMM vs dequantized reference
python -m tests.test_flex_attn                # FlexAttention vs reference
python -m tests.test_cpu_attn                 # host int8 attention, speed and accuracy
python -m tests.test_decode_attn              # Triton decode attention
python -m tests.test_prefill_rollback         # OOM restart keeps the request correct
python -m tests.test_prefix_reuse             # parked prefix reuse vs fresh prefill
python -m tests.test_spec                     # speculative decode, greedy output unchanged
python -m tests.test_dspark_accept            # drafter acceptance length
python -m tests.decode_drift                  # teacher-forced KL against the eager floor
```

End to end:

```bash
python -m scripts.generate --prompt "Explain in two sentences why the sky is blue."
python -m scripts.generate --needle 35000     # passkey retrieval in a 35K filler prompt
```

Tests named `sweep_*` and `probe_*` are measurements, not pass/fail checks. They are used to choose kernel tiles and to
find memory costs.

## The optimisation loop

Changes to speed are made one at a time, with the method in [bench/PLAN.md](../bench/PLAN.md):

1. Write down the expected effect and its ceiling first ([bench/THEORY.md](../bench/THEORY.md)).
2. Run a control, the change, and the control again, each with the same config. Use the median of several samples.
   The noise was about 1-2% on decode, so a difference inside that is not a result.
3. Check drift against the eager floor (`tests/decode_drift.py`). A change that moves KL outside the floor needs a
   labelled reason, such as the int8 host KV.
4. Accept or reject, and record it in the PLAN with its numbers, including rejections.

Benchmark runs go through `bench/bench.py`, which takes a config from `bench/configs/`. It refuses to run if another
model is loaded or the GPUs are busy. `bench/queue.sh` serialises runs with a file lock. Each run adds one line to
`bench/ledger.jsonl`.

## Conventions

- One change per commit, with the measured effect in the message when the change is about speed.
- Work on a branch. `main` is protected and takes changes by pull request.
- Never commit checkpoints, weights, logs or tokens. `.gitignore` covers the usual cases.
- Use the GitHub noreply address for commits in this repo. The pre-commit hook in `.githooks/` checks for personal
  data in staged lines and blocks commits to `main`. Enable it once per clone:

```bash
git config core.hooksPath .githooks
```
