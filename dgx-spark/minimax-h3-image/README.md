# minimax-h3-image-dgx-spark

Image-generation/editing HTTP service backed by
[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) with
**NVFP4 weights**, on the same DGX Spark (GB10, ARM64, sm_121a, 128 GB unified
memory) box that hosts vLLM. Drop-in sibling of `deploy/dgx-spark/qwen-image-2.1/`
— same OpenAI-shaped endpoints (`/v1/images/generations`, `/v1/images/edits`,
`/health`, `/v1/models`) and same host port (default **8002**), so clients
written for the FLUX.2-klein / Qwen-Image services work unchanged.

> **Status: written from the model cards and the ComfyUI v0.45.0 source, not
> yet run on a Spark.** Nothing here has been measured. The admission numbers
> are estimates (see below) and the first start is the real test of the
> ComfyUI/comfy-kitchen aarch64 + sm_121a path.

## Model

MiniMax-H3-Image is a 33.1B dense single-stream DiT (50 layers, hidden 5376),
Qwen3-VL text encoder, 16x VAE (24 latent channels). **One checkpoint does
text-to-image and editing** (up to 16 reference images; `<Picture n>` in the
prompt, upload order = n, picture 1 is the one edited). Distilled to **6 steps
with no CFG**; native resolution is **~16 MP** (4–20 MP works).

| Component | Official | Used here | Size |
|---|---|---|---|
| DiT | BF16, 66 GB | **NVFP4 (W4A4)**, community quant | 12.5 GB |
| Text encoder | Qwen3-VL-32B BF16, 67 GB | **NVFP4-AWQ** (Comfy-Org) | 15.7 GB |
| VAE | FP32, 2.3 GB | FP16 (Comfy-Org) | 1.2 GB |

~30 GB resident versus ~135 GB in BF16 — the BF16 stack does not fit next to
the LLMs on this box.

### Why ComfyUI instead of diffusers (the difference to qwen-image-2.1)

MiniMax ships the DiT only in BF16 and diffusers has no NVFP4 path for it. The
NVFP4 checkpoints that exist are **ComfyUI single files** (comfy-kitchen
block-scaled FP4, fused `qkv_proj`/`fc1`/`fc2`, a different key layout than
`transformer_diffusers/`). ComfyUI v0.44+ runs them natively on Blackwell, so
`server.py` is a thin shim: it downloads the weights, supervises a headless
ComfyUI child process, turns each request into an API-format graph (the same
graph as the official *MiniMax H3 Image* template with the prompt expander
off), submits it over ComfyUI's HTTP API and returns the PNG. Admission
control, defaults and error shapes follow qwen-image-2.1; the VAE-tiling and
cuDNN-attention machinery does not apply (ComfyUI owns the GPU allocator and
falls back to tiled VAE by itself).

### Weights and provenance

| File | Repo |
|---|---|
| `diffusion_models/MiniMax-H3-Image-ComfyUI-NVFP4.safetensors` | `BennyDaBall/MiniMax-H3-Image-ComfyUI-NVFP4` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `Comfy-Org/MiniMax-H3-Image` |
| `vae/minimax_h3_image_vae_fp16.safetensors` | `Comfy-Org/MiniMax-H3-Image` |

The DiT is a **third-party** quantization (GPTQ-derived solver, calibrated on
t2i + edit at 4 and 16 MP over the 6-step schedule; every `qkv_proj`/`out_proj`/
`fc1`/`fc2` of the 50 blocks is NVFP4, the other tensors are byte-identical to
the BF16 file). It is checked against the repo's `SHA256SUMS` after download
(`VERIFY_SHA256=0` to skip). Its card reports mean LPIPS 0.303 vs. BF16 at
16 MP (Comfy-Org's W4A8: 0.304) and 3.07 s at 2048² on an RTX 5090 — those are
the author's numbers on one card, not ours.
`LSDJesus/MiniMax-H3-Image-fp8-nvfp4` (`DIT_FILE=minimax_h3_image_pruned_nvfp4.safetensors`)
is the other NVFP4 DiT; `TEXT_ENCODER_FILE=text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
(27 GB) is the higher-precision text-encoder alternative.

**License.** MiniMax-H3-Image Community License Agreement. The derivative
repos state that it grants rights only outside the EU, UK, South Korea and the
US, has an acceptable-use policy, and that further use needs written
authorization from MiniMax (application form, Section IV of the license).
Read `LICENSE` in the model repo before deploying.

## Run

```
./start.sh          # builds, starts, waits for /health
./stop.sh
NO_CACHE=1 ./start.sh                  # rebuild without layer cache
COMFYUI_REF=v0.45.3 ./start.sh         # different ComfyUI (>= v0.44.0 required)
```

or `docker compose up --build`. First start downloads ~30 GB into
`./.cache/huggingface`; the HTTP server only answers once that and ComfyUI's
startup are done, and the model is loaded into GPU memory on the **first
request** (ComfyUI loads lazily — expect that request to be slow).

## API

```
curl -s localhost:8002/v1/images/generations -H 'content-type: application/json' -d '{
  "prompt": "<a detailed English description of the whole image>",
  "size": "4096x4096", "seed": 7
}' | jq -r '.data[0].b64_json' | base64 -d > out.png
```

- `size` `WxH` (default `2048x2048`, max edge 8192, max 20 MP). The model is
  tuned for ~16 MP (`4096x4096`, `4736x3552`, `5472x3072`, `6272x2688`) and
  works from ~4 MP. A request **below `MIN_GENERATION_AREA` (4 MP)** is sampled
  at that area (same aspect ratio, multiples of 32) and resized down with
  Lanczos, so the PNG is exactly the size asked for.
- `n` 1–4 (generated one after another), `seed`, `response_format: b64_json`.
- `steps` is accepted and ignored (fixed at 6). `negative_prompt` and
  `guidance_scale != 1` return 400, like the official servers.
- `/v1/images/edits`: multipart, repeated `image` fields; same other fields.
  Without `size` the output follows image 1's aspect ratio at ~4 MP
  (`EDIT_TARGET_PIXELS`). Up to `MAX_EDIT_IMAGES` (8) references; uploads over
  4096 px long edge are downscaled.
- No prompt expander (MiniMax-H3-Image-PE): short prompts give weaker results,
  so the caller should send a detailed description.

## Memory and admission

The 30 GB of weights are resident in the shared pool once the first request
has run. A request is admitted when the host's `MemAvailable` covers

```
ADMISSION_BASE_MB (3000) + (output_MP + n_refs × 1.0) × ADMISSION_MB_PER_MP (1200)
```

otherwise it waits up to `ADMISSION_WAIT_SECONDS` and then gets a 503 naming
the largest size that would fit. **These constants are guesses** (the DiT
activations at 16 MP plus VAE decode); `/health` reports `"calibrated": false`.
Measure the real peak on the first 4 MP and 16 MP runs (ComfyUI's log, `free`
before/after) and adjust `ADMISSION_MB_PER_MP`/`ADMISSION_BASE_MB`.
After every request the shim asks ComfyUI to free its cached intermediates
(`FREE_AFTER_REQUEST=1`) without unloading the models. The container runs with
`oom_score_adj=500`, so it is the first victim of a host OOM, as qwen-image-2.1.

## Open points to check on first start

- ComfyUI log should show comfy-kitchen's CUDA backend, not a Python fallback;
  without it NVFP4 runs dequantized and loses the speed benefit.
- `--use-ck-attention` is what the DiT's card was benchmarked with; if it fails
  on sm_121a set `COMFY_EXTRA_ARGS=` (empty).
- The NVCR 25.11 torch is older than the torch 2.14/CUDA 13.0 the card tested;
  if ComfyUI v0.45 rejects it, move the `FROM` to a newer NVCR tag.
