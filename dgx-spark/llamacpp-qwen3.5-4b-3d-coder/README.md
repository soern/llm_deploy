# llama.cpp deployment for ccore/Qwen3.5-4B-3D-Coder (NVIDIA DGX Spark)

`start.sh` runs [`ccore/Qwen3.5-4B-3D-Coder`](https://huggingface.co/ccore/Qwen3.5-4B-3D-Coder)
(GGUF Q8_0 by default) under llama.cpp's `llama-server` with full CUDA offload
and MTP speculative decoding from the model's built-in MTP layer, on an NVIDIA
DGX Spark (GB10, arm64, CUDA 13). Serves an OpenAI-compatible `/v1` API.

## Model

An **independent fine-tune** by CCORE based on `Qwen/Qwen3.5-4B` with a focus
on Three.js / 3D scene generation and general coding. Early preview — the
author is still training it.

- Architecture: same as Qwen3.5-4B (32 layers: 24 Gated DeltaNet + 8 full
  attention, 248K vocab, tied embedding/lm_head)
- Context: 262144 native, served at 131072 by default
- Sampling defaults (from model card): `temp=0.6, top_p=0.95, top_k=20, repeat_penalty=1.0`
- Thinks before answering by default (`THINKING=0` to disable)

## Files

Downloaded once by `start.sh` into `./.models/` (resumable):

| File | Repo | Size |
|---|---|---|
| `Qwen3.5-4B-3D-Coder-Q8_0.gguf` | `ccore/Qwen3.5-4B-3D-Coder` | ~4.2GB |
| `Qwen3.5-4B-3D-Coder-Q4_K_M.gguf` | same | ~2.7GB (optional) |

## MTP

Qwen3.5-4B ships one built-in MTP layer (`blk.32.nextn.*`). llama.cpp supports
it via `--spec-type draft-mtp` (PR #22673, May 2026). No separate drafter file
needed.

**Default: 3 draft tokens (`NUM_SPECULATIVE_TOKENS=3`).**

> **Caveat:** the model card includes an LM Studio note: *"disable multi-token
> prediction (MTP) for the model to work properly."* This suggests the MTP head
> in this specific fine-tune may not have been well-trained (the base model's
> MTP head was not retrained during the Three.js fine-tune). Test with
> `MTP=1` vs `MTP=0` before relying on it in production.

| Draft tokens | Est. speedup (code) | Est. speedup (prose) |
|---|---|---|
| 0 | 1.0x | 1.0x |
| 1 | ~1.3-1.4x | ~1.2x |
| 2 | ~1.4-1.5x | ~1.3x |
| 3 | ~1.4-1.5x | ~1.3x |
| 4+ | diminishing returns | diminishing returns |

Estimates based on Qwen3.5-4B base model MTP acceptance data (88-96% per
position for code, lower for free prose). The fine-tune's MTP acceptance may
differ.

## Usage

```bash
./start.sh                                    # Q8_0, MTP 3 draft tokens, thinking on
MODEL_FILE=Qwen3.5-4B-3D-Coder-Q4_K_M.gguf ./start.sh   # 4-bit (faster, smaller)
NUM_SPECULATIVE_TOKENS=0 ./start.sh           # MTP off
THINKING=0 ./start.sh                         # answer directly by default
PORT=8020 ./start.sh                          # change port (default 8011)
./stop.sh
```

| Variable | Default | Notes |
|---|---|---|
| `MODEL_FILE` | `Qwen3.5-4B-3D-Coder-Q8_0.gguf` | set to `Qwen3.5-4B-3D-Coder-Q4_K_M.gguf` for 4-bit |
| `SERVED_MODEL_NAME` | `qwen3.5-4b-3d-coder` | |
| `PORT` | `8011` | |
| `CTX_SIZE` | `131072` | model max 262144 |
| `PARALLEL` | `4` | 4 slots, each gets `CTX_SIZE / 4` |
| `CACHE_TYPE` | `f16` | `q8_0` halves KV cache memory |
| `BATCH_SIZE` / `UBATCH_SIZE` | `2048` / `512` | |
| `NUM_SPECULATIVE_TOKENS` | `3` | MTP draft tokens, `0` = off |
| `THINKING` | `1` | `0` = answer directly; requests can override via `chat_template_kwargs` |
| `TEMP` / `TOP_P` / `TOP_K` | `0.6` / `0.95` / `20` | model card defaults |
| `REPEAT_PENALTY` | `1.0` | |
| `GPU_DOCKER_ARG` | `--gpus all` | CDI-only setup: `--device nvidia.com/gpu=all` |
| `IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda13` | |
| `HF_TOKEN` | unset | not needed (ungated repo) |

## System prompt for Three.js scenes

The model was trained with this system prompt for 3D generation:

```text
Use only the Three.js core ES module from
https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js.
Do not import addons or legacy examples/js paths;
implement any camera controls directly inside the HTML.
```

## Wiring into NixClaw

`config/agent.yaml`:

```yaml
backend: "vllm"            # llama-server speaks the same OpenAI /v1 API
vllm:
  host: "http://<spark>:8011"
  model: "qwen3.5-4b-3d-coder"
  options:
    context_window: 32768        # CTX_SIZE / PARALLEL
    max_tokens: 8192             # thinking counts against this
    max_concurrent_requests: 4   # match PARALLEL
```

## Not verified yet

- Whether the ccore GGUF files actually contain the MTP layer
  (`blk.32.nextn.*`, `nextn_predict_layers=1`). The model card's "disable MTP"
  note implies the layer is present (otherwise there'd be nothing to disable),
  but it may not have been retrained during the Three.js fine-tune.
- Decode speed on the Spark with and without MTP.
- MTP acceptance rate for this specific fine-tune.
- Whether the `ghcr.io/ggml-org/llama.cpp:server-cuda13` image ships GB10
  (sm_121) kernels; `start.sh` warns if no layers were offloaded to GPU.
