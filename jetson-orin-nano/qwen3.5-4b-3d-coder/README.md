# llama.cpp deployment for ccore/Qwen3.5-4B-3D-Coder (NVIDIA Jetson Orin Nano, 8GB)

`start.sh` runs [`ccore/Qwen3.5-4B-3D-Coder`](https://huggingface.co/ccore/Qwen3.5-4B-3D-Coder)
(GGUF Q4_K_M) under llama.cpp's `llama-server` with full CUDA offload and
MTP speculative decoding from the model's own MTP layer, on a Jetson Orin Nano
running **JetPack 7 / L4T R39** (CUDA 13). Serves an OpenAI-compatible `/v1` API.

Fine-tune of `Qwen/Qwen3.5-4B` focused on Three.js / 3D scene generation and
general coding. Same base architecture as `../qwen3.5-4b` (Gated DeltaNet +
full-attention hybrid, 248K vocab), so the sizing and MTP notes there apply
directly.

All Jetson deploys share the same `Dockerfile`, image tag
(`nixclaw/llama-server-jetson-orin:local`) and port 8000, so run only one at
a time; `start.sh` refuses to start if port 8000 is already serving. See the
Qwen3.5-4B deploy's README for why llama.cpp rather than Ollama, vLLM or
NVFP4 on this board.

## Files

Downloaded once by `start.sh` into `./.models/` (resumable):

| File | Repo | Size | When |
|---|---|---|---|
| `Qwen3.5-4B-3D-Coder-Q4_K_M.gguf` | `ccore/Qwen3.5-4B-3D-Coder` | ~2.7GB | always |
| `Qwen3.5-4B-3D-Coder-Q8_0.gguf` | same | ~4.2GB | `MODEL_FILE=Qwen3.5-4B-3D-Coder-Q8_0.gguf` |
| `mmproj-Qwen3.5-4B-BF16.gguf` | same | 0.64GB | `ENABLE_MMPROJ=1` |

> The ccore GGUFs are built from the model's full FP16 weights, so the MTP
> layer (`blk.32.nextn.*`) is included. This differs from unsloth's plain
> `Qwen3.5-4B-GGUF` files, which drop it.

## Sizing (8GB unified RAM/VRAM, ~6.8GB available)

Estimates, not measured on the board:

| | Q4_K_M |
|---|---|
| Weights (incl. MTP layer) | ~2.7GB |
| KV cache, 98304 tokens @ q8_0 (~19KB/token incl. MTP layer) | ~1.9GB |
| DeltaNet state | ~50MB per slot |
| CUDA context + compute buffers | ~0.5-1GB |

Q4_K_M is the safe default for this 8GB board. `Q8_0` (~4.2GB) fits too but
leaves less headroom; lower `CTX_SIZE` if it OOMs.

## MTP

Same story as `../qwen3.5-4b`: one built-in MTP layer, enabled via
`--spec-type draft-mtp` (llama.cpp, PR #22673, May 2026). No separate
drafter file.

> **Caveat:** the ccore model card includes an LM Studio note: *"disable
> multi-token prediction (MTP) for the model to work properly."* This
> suggests the MTP head in this specific fine-tune may not have been
> well-trained (the base model's MTP head was not retrained during the
> Three.js fine-tune). Test with `NUM_SPECULATIVE_TOKENS=2` vs `=0` before
> relying on it in production.

| Draft tokens | Est. speedup (code) | Est. speedup (prose) |
|---|---|---|
| 0 | 1.0x | 1.0x |
| 1 | ~1.3-1.4x | ~1.2x |
| 2 | ~1.4-1.5x | ~1.3x |
| 3 | ~1.4-1.5x | ~1.3x |

## Usage

```bash
cd deploy/jetson-orin-nano/qwen3.5-4b-3d-coder
../qwen3.5-4b/stop.sh                  # or whichever Jetson deploy is running
./start.sh                                   # Q4_K_M, MTP 2 draft tokens, thinking on
MODEL_FILE=Qwen3.5-4B-3D-Coder-Q8_0.gguf ./start.sh   # near-lossless
NUM_SPECULATIVE_TOKENS=0 ./start.sh          # MTP off
THINKING=0 ./start.sh                        # answer directly
ENABLE_MMPROJ=1 ./start.sh                   # with image input
REBUILD=1 ./start.sh                         # rebuild the shared image (newer llama.cpp)
./stop.sh
```

Smoke test:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-3d-coder","chat_template_kwargs":{"enable_thinking":false},
       "messages":[{"role":"user","content":"Sag in einem Satz hallo."}]}'
```

## Wiring into NixClaw

`config/agent.yaml`:

```yaml
backend: "vllm"            # llama-server speaks the same OpenAI /v1 API
vllm:
  host: "http://<jetson-ip>:8000"
  model: "qwen3.5-4b-3d-coder"
  options:
    context_window: 98304        # match CTX_SIZE / PARALLEL
    max_tokens: 8192             # thinking counts against this
    max_concurrent_requests: 1   # match PARALLEL
```

## Environment overrides

| Var | Default | Notes |
|-----|---------|-------|
| `MODEL_REPO` / `MODEL_FILE` | `ccore/Qwen3.5-4B-3D-Coder` / `Qwen3.5-4B-3D-Coder-Q4_K_M.gguf` | |
| `ENABLE_MMPROJ` | `0` | `1` = image input, +0.64GB |
| `NUM_SPECULATIVE_TOKENS` | `2` | MTP draft tokens per step, `0` = off |
| `THINKING` | `1` | `0` = `--reasoning off`; requests can override via `chat_template_kwargs.enable_thinking` |
| `CTX_SIZE` | `98304` | total across slots; model maximum 262144 |
| `CACHE_TYPE` | `q8_0` | KV cache type (K and V) |
| `PARALLEL` | `1` | slots; each gets `CTX_SIZE / PARALLEL` |
| `BATCH_SIZE` / `UBATCH_SIZE` | `1024` / `256` | lower = smaller prefill memory spike |
| `TEMP` / `TOP_P` / `TOP_K` | `0.6` / `0.95` / `20` | model card defaults (thinking on) |
| `PRESENCE_PENALTY` | `1.0` | model card |
| `SERVED_MODEL_NAME` | `qwen3.5-4b-3d-coder` | |
| `IMAGE` | `nixclaw/llama-server-jetson-orin:local` | shared with the other Jetson deploys |
| `LLAMA_CPP_REF` | `master` | llama.cpp git ref, resolved to a commit when building |
| `BUILD_JOBS` | `3` | parallel nvcc jobs; higher OOMs the 8GB board |
| `REBUILD` | `0` | `1` rebuilds the image |
| `PORT` | `8000` | |
| `CONTAINER_NAME` | `llama-qwen3.5-4b-3d-coder-jetson` | |
| `HF_TOKEN` | unset | not needed (ungated repo) |

## Not verified yet

Nothing has run on the board yet: memory, decode speed, MTP acceptance and
speedup for this specific fine-tune, and whether the ccore GGUF's MTP head is
trained well enough for `--spec-type draft-mtp` to help.
