# sglang-qwen4-35b-a3b-nvfp4-dgx-spark

SGLang launch config for **Qwen4-35B-A3B (NVFP4)** on the DGX Spark (GB10, sm_121a),
with a **switchable speculative-decoding strategy** (`dflash2` default, `mtp` fallback).

This is an alternative serving stack to the Qwen3.8 deploys in this directory — a
different model generation (Qwen4), so it does **not** share the Qwen3.8 chat template
or draft model. Run **one serving container at a time** (GB10 has no memory for two);
relaunch whichever you want with its own `start.sh`.

## Model

**Qwen4-35B-A3B** — 35B total / ~3B active parameters, Mixture-of-Experts (256 routed
experts), hybrid **Gated-DeltaNet (GDN)** linear attention interleaved with full
**Qwen Sparse Attention (QSA)**, plus hyper-connections, n-gram embeddings, and an
**in-checkpoint multi-token-prediction (MTP)** head. Day-0 recipe from the official
SGLang cookbook:

- https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B (hw=dgx-spark, variant=35b-a3b)

## Which checkpoint: NVFP4 vs FP8 vs BF16

All three use the same QSA/GDN/speculative stack on the Spark
(`--qsa-indexer-dtype fp8_e4m3`, FlashInfer GDN prefill/decode, `--mamba-ssm-dtype bfloat16`).
They differ in where the PLE (n-gram embedding) table lives and in memory headroom:

| Precision | Model ID | Total weights (incl. ~19 GiB PLE) | PLE placement | `--mem-fraction-static` | Free-RAM headroom |
|---|---|---|---|---|---|
| **NVFP4** (default) | `RadixArk/Qwen4-35B-A3B-NVFP4` | ~44 GiB | in GPU (`--no-ple-offload-embedding`) | `0.65` | ~27–31 GiB |
| FP8 | `Qwen/Qwen4-35B-A3B-FP8` | ~56 GiB | unified RAM | `0.60` (MTP) / `0.65` (DFlash2) | less |
| BF16 | `Qwen/Qwen4-35B-A3B` | ~106 GiB (incl. ~38 GiB PLE) | NVMe (`--ple-offload-backend file`) | `0.70` | tight |

**NVFP4 is the recommended default**: lightest footprint, largest headroom, and on SM12x
SGLang auto-selects Marlin for the ModelOpt NVFP4 routed experts (NVFP4 weights, BF16
activations) — the fastest decode path. Pick FP8 only if you need a bit more quality
margin on hard reasoning/long code and can spare ~12 GiB; BF16 is generally too heavy
for the Spark given the ~38 GiB PLE offload.

Select the precision with `QUANT` (default `nvfp4`):

```bash
QUANT=fp8 ./start.sh                  # Qwen/Qwen4-35B-A3B-FP8 + DFlash2 (mem-fraction 0.65)
QUANT=fp8 SPEC_ALGO=mtp ./start.sh    # FP8 + native MTP (mem-fraction 0.60)
```
`QUANT=fp8` applies the cookbook's FP8 recipe automatically: no
`--no-ple-offload-embedding` (PLE stays in unified RAM) and the matching
`--mem-fraction-static`. `BF16` is not supported by this script.

## Speculative decoding: MTP vs DFlash2

`SPEC_ALGO` (env, default `dflash2`) selects the draft strategy at launch:

- **`dflash2`** — block-diffusion draft model `RadixArk/Qwen4-35B-A3B-Dflash2`
  (`block_size=8`, `--speculative-use-block-verification`). Fastest.
  ⚠️ **Caveat on the Spark:** the Qwen4 DFlash hidden-state-capture change is **not yet
  in the published `lmsysorg/sglang:qwen4` image**, so the draft runs with a BF16 KV
  cache and the target falls back to BF16 KV instead of the default FP4 KV. The cookbook
  marks this combo `verified` but with that warning. If DFlash2 fails to boot or behaves
  poorly on your box, drop to `mtp`.
- **`mtp`** — the **native** in-checkpoint MTP head (NEXTN 3/1/4). No extra model
  download, ~10–12 GB less memory, and it is the fully-verified path on the Spark for
  both FP8 and NVFP4. Slower than DFlash2 but the safe, low-friction option.

Switching is a one-line env override:

```bash
SPEC_ALGO=mtp ./start.sh
SPEC_ALGO=none ./start.sh    # no speculative decoding: least memory, no draft model
```

## What this config does, and why

The launch flags are copied **verbatim** from the SGLang cookbook's DGX Spark (GB10)
recipe for the NVFP4 + DFlash2 combo, plus the shared QSA/GDN stack. The `--chat-template`
and the `SPEC_ALGO` switch are local additions (see below); everything else is
cookbook-faithful.

| Flag | Value | Why |
|---|---|---|
| `--model-path` | `RadixArk/Qwen4-35B-A3B-NVFP4` | NVIDIA ModelOpt NVFP4 checkpoint (NVFP4 MLPs/experts, BF16 activations) |
| `--trust-remote-code` | | Qwen4 tokenizer/processor ships custom code |
| `--tp 1` | | single GPU (DGX Spark is one GB10) |
| `--no-ple-offload-embedding` | | keep the PLE table in GPU memory (NVFP4 path) |
| `--mem-fraction-static 0.65` | | cookbook value for NVFP4 on the Spark across all strategies |
| `--qsa-indexer-dtype fp8_e4m3` | | QSA indexer dtype (same across all Qwen4 quants) |
| `--linear-attn-prefill/decode-backend flashinfer` | | FlashInfer GDN prefill/decode (SM12x path) |
| `--mamba-ssm-dtype bfloat16` | | GDN/linear-attention SSM state dtype |
| `--reasoning-parser qwen4 --tool-call-parser qwen4` | | Qwen4-specific parsers (supersedes `qwen3` used by the Qwen3.8 deploy) |
| `--chat-template` | bundled `chat_template.jinja` | Official Qwen4 template + one nixclaw patch (see below) |
| DFlash2 (default) | `--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification` | Cookbook NVFP4+DFlash2 combo |
| MTP (alt) | `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` | Native in-checkpoint MTP head |
| `--max-running-requests` | `8` | concurrency ceiling |
| Docker | `--memory 100g --memory-swap 100g --shm-size 16g --network host --ipc host` + `--gpus all` | hard host-RAM cap; no `--privileged` needed. Override `GPU_DOCKER_ARG` if the container can't see the GPU |

### Intentionally NOT set (vs the Qwen3.8 deploy)

- No `--enable-torch-compile` / `--num-continuous-decode-steps` — the Qwen4 cookbook
  recipe doesn't set them; don't add tuning flags you can't source. Trial and measure
  before adding.
- No `--kv-cache-dtype` — the Qwen4 NVFP4 recipe leaves it to SGLang defaults (the
  Qwen3.8 deploy set `fp8_e4m3` because that checkpoint declared no KV quant; Qwen4's
  cookbook doesn't).
- **`MAX_TOTAL_TOKENS=524288` is pinned by default.** `--mem-fraction-static` is a
  fraction of memory *free at startup*, so the auto-sized pool differs wildly with the
  box's state (measured here: 895k tokens on an empty box vs ~263k with qwen-image
  loaded). Pinning `--max-total-tokens` makes the KV+mamba pool an absolute size
  (~5.1 GB measured for 524288 with NVFP4+DFlash2) no matter what else is loaded;
  `--mem-fraction-static` then acts only as a ceiling. `MAX_MAMBA_CACHE_SIZE` stays
  unset. `MAX_TOTAL_TOKENS=""` restores free-memory sizing.

### Chat template

`chat_template.jinja` is the **official Qwen4** `tokenizer-compat/chat_template.jinja`
(from `Qwen/Qwen4-35B-A3B` on HF) with **one nixclaw patch**: the default
`reasoning_effort` is `'low'` instead of `'high'` (Qwen3.8 convention — the model
overthinks; Pi/nixclaw send `reasoning_effort` explicitly, so this only affects the
no-override fallback). The Qwen3.8 deploy's other two patches are already handled
**natively** by the Qwen4 template: mid-conversation system/`developer` messages are
rendered as their own system turn, and `developer` maps to `system`. Supported
`reasoning_effort` values: `xhigh`, `high`, `low`, `off`.

### Sampling

The cookbook's "Recommended Sampling Parameters" section says to follow the checkpoint's
`generation_config.json`. For this model that is: `temperature=1.0`, `top_p=0.95`,
`top_k=20`, `do_sample=true`. SGLang picks these up from the checkpoint automatically;
override per-request if needed.

## Memory budget

The DGX Spark shares a single **128 GB unified memory pool** between GPU allocations and
the offloaded PLE table. NVFP4 keeps PLE in GPU memory, leaving ~27–31 GiB headroom at
`--mem-fraction-static 0.65`. Treat that as the validated operating point.

Watch host `MemAvailable` (not `nvidia-smi`, which reports "Not Supported" for memory on
this unified-memory hardware) and `journalctl -u earlyoom`. If you bump
`mem-fraction` or run concurrent heavy tenants, expect `earlyoom` SIGTERM kills
(`exit code -15`) rather than a hard freeze — same behaviour as the Qwen3.8 deploy.

## Measured on this box (2026-12-04/05)

`bench.py` (streaming, unique cache-busting prompts per run, 2 runs per size, thinking
off, 400 output tokens, DFlash2 active, NVFP4). Prefill tok/s = prompt tokens / TTFT;
decode tok/s = (completion_tokens-1) / streamed-token span. Server-reported token
counts (`usage`). Run 1 of each size is slower than run 2 (first long prompt of a new
size pays a warm-up cost); the table uses run 2 (steady state).

| Prompt | TTFT | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| ~10k (10,073) | 2.3 s | 4,397 | 44.3 |
| ~50k (49,963) | 11.4 s | 4,390 | 45.1 |
| ~100k (99,970) | 24.0 s | 4,159 | 46.5 |

Re-run 2026-12-05 with the pinned `MAX_TOTAL_TOKENS=524288` (pool ~263k): 4,382/44.0,
4,380/45.1, 4,130/45.9 — unchanged within noise.

- **Prefill** ~4.4k tok/s and near-flat from 10k to 100k (only ~5% drop at 100k —
  the hybrid linear-attention architecture scales well); **decode** ~45 tok/s with no
  visible degradation up to 100k context.
- DFlash2 average accept length ~2.2–3.2 of 8, so the decode figure includes
  speculative gain; code/structured output may differ. Concurrency >1 not measured.
- Server memory accounting (get_server_info), NVFP4+DFlash2: weights ~45–47 GB;
  KV+mamba pool scales with the token cap (895k tokens ≈ 17.3 GB → 263k ≈ 5.1 GB →
  714k ≈ 13.8 GB); graphs ~5 GB.

## Known gaps — verify before cutting over

- **DFlash2 on the Spark** carries the BF16-KV-fallback caveat above (hidden-state
  capture change not in the published image). Confirm DFlash2 actually boots and
  sustains throughput on your box before relying on it; `SPEC_ALGO=mtp` is the safe
  fallback.
- **Vision/multimodal**: Qwen4-35B-A3B ships `vision_config` / `preprocessor_config`, so
  the checkpoint is multimodal-capable — but the launch command sets no multimodal flags.
  Test against your vision path before relying on it.
- **No numbers beyond 100k** context measured on this box (prefill at 263k+ would take
  minutes). The cookbook only verified the DGX Spark cells as "boot and serve"
  (concurrency 1, ISL 8192 / OSL 1024); the tok/s figures quoted on the page (e.g.
  NVFP4+DFlash2 320 tok/s @ c=1) are for the RTX PRO 6000, **not** the Spark.
- **No `--api-key` set**, matching the rest of this repo's posture (trusted internal
  network).

## Prerequisites

- Weights are **not gated**; no `HF_TOKEN` required (set it only if you switch to a
  gated `MODEL_ID`).
- ~50 GB+ free disk for the NVFP4 checkpoint (+ the DFlash2 draft if you use the
  default) and caches under `.cache/huggingface` and `.cache/sglang-runtime`.
- Docker with the NVIDIA Container Toolkit. `start.sh` defaults to `--gpus all`; if the
  container can't see the GPU, the cookbook notes the Spark is CDI-only (no `nvidia`
  runtime) — retry with `GPU_DOCKER_ARG="--device nvidia.com/gpu=all" ./start.sh`.
- Port 8000 free (override `PORT` if running alongside another variant).
- The box to itself — no other inference server running concurrently.

## Deploy

```bash
cd dgx-spark/sglang-qwen4-35b-a3b-nvfp4
./start.sh          # pulls the image, downloads the checkpoint (+DFlash2 draft), waits for readiness
# or:
SPEC_ALGO=mtp ./start.sh
```

Useful overrides (env, see top of `start.sh`): `SPEC_ALGO`, `MODEL_ID`,
`MEM_FRACTION_STATIC`, `MAX_RUNNING_REQUESTS`, `MAX_TOTAL_TOKENS` (default 524288), `MAX_MAMBA_CACHE_SIZE`,
`PORT`, `CONTAINER_NAME`, `SERVED_MODEL_NAME`, `IMAGE`, `GPU_DOCKER_ARG`,
`DRAFT_MODEL_ID`, `MTP_NUM_STEPS`, `MTP_NUM_DRAFT_TOKENS`.

First boot takes a while (weight load + CUDA graph capture); later boots reuse the
compile caches under `.cache/sglang-runtime`. Pulling a new `IMAGE` or switching
`MODEL_ID` invalidates the caches and costs one slow boot.

### First boot stuck at "will attempt download" (no network traffic)

If the log shows `Local HF snapshot ... has no files matching ['*.safetensors'...]; will
attempt download` and then nothing, the ~48 GB shard download is hung (hf_xet in the
container is the usual suspect). Pre-download on the host, then start:

```bash
./stop.sh
export HF_HOME=$PWD/.cache/huggingface HF_HUB_DISABLE_XET=1
hf download RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2     # only for SPEC_ALGO=dflash2
./start.sh
```
Or just `HF_HUB_DISABLE_XET=1 ./start.sh`.

## Auto-restart and OOM kill order

Same two protections as the Qwen3.8 deploy:

**OOM kill order** (GPU allocations don't count toward `oom_score` on unified memory,
so `--oom-score-adj` sets the order):

| Container | `OOM_SCORE_ADJ` | Killed |
|---|---|---|
| `qwen3-tts` | +800 | first |
| `qwen-image-2.1` | +500 | second |
| `sglang-qwen4-35b-a3b-nvfp4` | -900 | last |

**Watchdog** (`watchdog.sh` via `sglang-watchdog.service`): checks every 30 s; restarts
after crash/OOM/reboot once memory is free, restarts a hung server
(`/health` failing 10× in a row **and** no batch log line for 5 min), gives a fresh start
up to 30 min, and stops lower-priority containers when memory drops. Install:

```bash
sed -e "s|@WORK_DIR@|$PWD|" -e "s|@USER@|$USER|" sglang-watchdog.service \
  | sudo tee /etc/systemd/system/sglang-watchdog.service >/dev/null
sudo systemctl daemon-reload && sudo systemctl enable --now sglang-watchdog
```

Stop on purpose with `./stop.sh` (removes the container, which the watchdog leaves
alone). A plain `docker stop` looks like a crash and gets restarted.

## Verify before cutting over

```bash
curl -s http://127.0.0.1:8000/v1/models | jq
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"stream":false}' | jq
```

Then run a short tool-calling / reasoning probe and compare against the Qwen3.8 baseline
before pointing any client at it. For the prefill/decode throughput probe:
`./bench.py --sizes 10000 50000 100000 --runs 2` (see "Measured on this box" above).

## Rollback

```bash
./stop.sh
# relaunch the previous serving container, e.g. ../sglang-qwen3.8/start.sh
```

## Sources

- [SGLang official cookbook: Qwen4-35B-A3B](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) — DGX Spark (GB10) NVFP4 + MTP / DFlash2 recipes, unified-memory sizing, verified status
- [Qwen/Qwen4-35B-A3B (HF)](https://huggingface.co/Qwen/Qwen4-35B-A3B) — model card, `config.json`, `generation_config.json`, `tokenizer-compat/chat_template.jinja`
- [RadixArk/Qwen4-35B-A3B-NVFP4 (HF)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) — default checkpoint
- [RadixArk/Qwen4-35B-A3B-Dflash2 (HF)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) — DFlash2 draft model
- `../sglang-qwen3.8/` — sibling deploy; shared chat-template conventions, watchdog, OOM-kill ordering, and page-cache eviction helper
