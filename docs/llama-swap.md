# llama-swap entry (applied 2026-11-27, user approved)

Added to `~/llama/config.yaml` before `groups:` (backup: `~/llama/config.yaml.bak-20261127-inkling`).
llama-swap runs with `--watch-config`, so no restart is needed.

```yaml
  inkling-2m:
    cmd: /bin/bash /home/<user>/inkling/engine/scripts/serve.sh ${PORT}
    ttl: 7200
    name: "Inkling 2 Mini NVFP4 (custom engine, 4 streams, 2M shared pool)"
    checkEndpoint: /health
    capabilities:
      in: [text]
      out: [text]
      context: 1048576
```

Notes:
- `serve.sh` binds 127.0.0.1 and llama-swap proxies to it; startup is ~10 s for weights plus the time to
  pin the host pool (2M tokens int8 = 31.5 GiB).
- The engine needs both GPUs to itself; llama-swap's one-model-at-a-time swapping already guarantees that.
- Thinking is always on; `reasoning_effort` (`none`..`max`) or `chat_template_kwargs.enable_thinking=false`
  select the effort. Default effort is `low` (`--effort`).

Dashboard: `http://<pc-ip>:8080/ui/` -> Activity shows per-request prompt tok/s and generation tok/s
(the server emits llama.cpp-style `timings`); raw: `/api/metrics/activity`, `/api/metrics/stats`.
Cold load ~40 s (weights, 31.5 GiB pinned pool, compile/graph warm-up), then the first request is fast.
