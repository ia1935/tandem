# llama-swap entry (proposed, not applied)

`~/llama/config.yaml` is outside `~/inkling/`, so this is added only with the user's go-ahead.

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
