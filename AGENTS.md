# inkling-engine

Custom inference engine for Inkling 2 Mini on the 2x RTX 3060 PC. Design: DESIGN.md.

## Workflow
- Write code on the Mac (this repo). Deploy to the PC with `scripts/deploy.sh`; run/test there.
- Commit often: one small commit per working step, push to origin/main after each.
- Never commit checkpoints, weights, logs, or tokens.

## PC (<pc-host>, <pc-ip>)
- Allowed only inside `~/inkling/`: `engine/` = deployed code (overwritten by deploy), `ckpt/` = checkpoint, `runs/` = logs/bench output.
- Nothing outside `~/inkling/`. Do not touch llama-swap config until milestone 4.
