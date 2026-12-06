# Serving

Tandem exposes an OpenAI-compatible Chat Completions API. It runs on one port, one model, and up to four concurrent
streams.

## Start the server

```bash
bash scripts/serve.sh 5902
```

`serve.sh` sets the tuned environment variables and runs `python -m inkling.server` with the flags below. The defaults
are the best measured configuration for this box. You can override any of them with environment variables, and
extra flags are passed through to the server:

```bash
bash scripts/serve.sh 5902 --effort medium --default-max-tokens 8192
```

The server binds to `127.0.0.1`. Put a reverse proxy or llama-swap in front of it for anything beyond local use.

## Flags

| Flag | Default in `serve.sh` | What it does |
|---|---|---|
| `--port` | 5902 | Listen port (first argument to `serve.sh`) |
| `--slots` | 4 | Concurrent streams |
| `--pool-tokens` | 2,000,000 | Shared host KV pool, in tokens. Costs about 16.5 KiB of RAM per token. |
| `--max-model-len` | 1,048,576 | Longest prompt plus output accepted per request |
| `--gpu-ctx` | 16384 | Positions per slot mirrored on the GPU. Past this, far attention runs on the CPU. |
| `--kv` | int8 | Host pool format. `bf16` doubles the RAM use and does not fit at 2M. |
| `--chunk` | 2048 | Prefill chunk size |
| `--shared-chunk` | 512 | Prefill chunk while other streams decode |
| `--decode-share` | 0.5 | GPU time share for decode while a prompt prefills |
| `--graphs` | on | CUDA graphs for decode |
| `--spec` | on | Speculative decoding with the DSpark drafter |
| `--spec-kmax` | 4 | Longest draft per step (adaptive from 0) |
| `--draft-ctx` | 1040 | Context positions the drafter keeps per slot |
| `--min-reuse` | 512 | Shortest shared prefix that is reused from a parked slot |
| `--effort` | low | Default reasoning effort: `none`, `low`, `medium`, `high`, `max` |
| `--default-max-tokens` | 4096 | `max_tokens` when the request does not set it |
| `--ckpt` | `~/inkling/ckpt` | Checkpoint directory |
| `--devs` | `1,0` | CUDA ids; the first holds layers below `--split` and the head |
| `--split` | 13 | First layer on the second GPU |
| `--threads` | 6 | CPU threads for host attention |

The environment variables `serve.sh` sets (`INKLING_*`) choose kernels and paths. Their meanings are in
[ARCHITECTURE.md](ARCHITECTURE.md) and in the comments in `scripts/serve.sh`. Compile and Triton caches go in
`~/inkling/cache` by default, because `/tmp` may be a RAM disk that clears on reboot.

## Startup

Cold start takes about two minutes, with empty compile caches. Warm start takes about a minute. The time goes to
loading the weights, pinning the 31.5 GiB host pool, and compiling and capturing graphs. The server warms up with 2
to 4 concurrent requests so the first real batch is not slow.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming (`"stream": true`), tool calls, `reasoning_content` |
| `GET /v1/models` | Lists the model id `inkling-2-mini` |
| `GET /` | Web UI: chat, and a live monitor |
| `GET /stats` | Monitor data as JSON (tok/s, pool use, VRAM, request states) |
| `GET /health` | Liveness check |

Example:

```bash
curl http://127.0.0.1:5902/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Summarise the attached notes."}],
  "reasoning_effort": "low",
  "max_tokens": 512,
  "stream": true
}'
```

Supported: system, developer and user roles; text part arrays; `max_completion_tokens`; `stop`; `stream_options`
with `include_usage`; tools with `tool_choice` set to `none` or `auto`; `seed`. Errors use OpenAI error objects.

Not supported: `n > 1`, image input, `logprobs`, forced `tool_choice`.

Thinking is always on. Choose the effort per request with `reasoning_effort`, or turn thinking off with
`chat_template_kwargs: {"enable_thinking": false}`. `none` is the lowest effort that still reasons, per the model card.

## llama-swap

The engine was run behind [llama-swap](https://github.com/mostlygeek/llama-swap), which loads one model at a time.
This entry starts the engine on demand and stops it after an idle period:

```yaml
models:
  inkling-2m:
    cmd: /bin/bash /path/to/tandem/scripts/serve.sh ${PORT}
    ttl: 7200
    name: "Inkling 2 Mini (custom engine, 4 streams, 2M shared pool)"
    checkEndpoint: /health
    capabilities:
      in: [text]
      out: [text]
      context: 1048576
```

Replace `/path/to/tandem` with your clone. The engine needs both GPUs to itself. llama-swap's one-model-at-a-time
behaviour guarantees that.

Through llama-swap the model id is `inkling-2m`. Activity in the llama-swap UI shows per-request prompt and
generation tok/s, because the server emits llama.cpp-style `timings`.

## Monitoring

- The web UI at the server root shows requests, per-request speeds, slot and pool state, and VRAM.
- `/stats` returns the same data as JSON.
- The server log has one line per request lifecycle event (admitted, prefill chunk, first token, finished).
- `tests/test_openai_compat.py` runs the OpenAI compatibility checks against a running server:

```bash
.venv/bin/python -m tests.test_openai_compat --base http://127.0.0.1:5902 --model inkling-2-mini
```

## Limits to plan around

- **Memory:** a request that does not fit the pool is queued until there is room, or fails with an error if its prompt
  alone is larger than the pool.
- **Long context:** decode speed falls with context, because the far attention reads host RAM. See
  [PERFORMANCE.md](PERFORMANCE.md).
- **Concurrency:** decode is shared between streams. While a long prompt prefills, each decoding stream runs at roughly
  half speed.
