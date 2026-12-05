#!/usr/bin/env bash
set -euo pipefail

# SGLang launch script for Qwen4-35B-A3B (NVFP4) on NVIDIA DGX Spark (GB10, sm_121a).
# Day-0 recipe from the official SGLang cookbook:
#   https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B  (hw=dgx-spark, variant=35b-a3b)
#
# Speculative decoding is switchable via SPEC_ALGO:
#   dflash2 (DEFAULT)  - block-diffusion draft (RadixArk/Qwen4-35B-A3B-Dflash2), fastest.
#                        CAVEAT: on the published lmsysorg/sglang:qwen4 image the Qwen4
#                        DFlash hidden-state capture change is NOT yet in, so the draft
#                        runs with a BF16 KV cache and the target falls back to BF16 KV
#                        instead of the default FP4 KV. If it fails to boot, switch to
#                        SPEC_ALGO=mtp.
#   mtp   - native in-checkpoint multi-token-prediction head (NEXTN 3/1/4). No extra
#           download, ~10-12 GB less memory, fully "verified" on the Spark for both
#           FP8 and NVFP4. Slower than DFlash2 but the safe path.
#
# This is a plain `docker run` against the official upstream image, same pattern as the
# sibling sglang-qwen3.8 deploy -- no custom image build, no sudo.
#
# Flags below are copied verbatim from the SGLang cookbook's DGX Spark (GB10) recipe for
# the selected quant/strategy combo. NVFP4 keeps the PLE embedding table in GPU memory
# (--no-ple-offload-embedding) with --mem-fraction-static 0.65.

# NVFP4 checkpoint: NVIDIA ModelOpt (NVFP4 routed experts, BF16 activations).
# PLE table (~19 GiB) stays in GPU memory via --no-ple-offload-embedding.
# Total weights ~44 GiB -> ~27-31 GiB free unified-memory headroom on the Spark.
# FP8 alternative: Qwen/Qwen4-35B-A3B-FP8 (heavier, ~56 GiB, PLE stays in host RAM;
#   that combo also drops --no-ple-offload-embedding and uses --mem-fraction-static 0.60).
# MODEL_ID is derived from QUANT below (nvfp4 -> RadixArk/Qwen4-35B-A3B-NVFP4,
# fp8 -> Qwen/Qwen4-35B-A3B-FP8); override MODEL_ID explicitly if needed.

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4}"
# Official SGLang Qwen4 image (NVIDIA path). The cookbook publishes this one tag for
# DGX Spark; there is no digest-pinned release, so pull once and reuse the local copy.
IMAGE="${IMAGE:-lmsysorg/sglang:qwen4}"
CONTAINER_NAME="${CONTAINER_NAME:-sglang-qwen4-35b-a3b-nvfp4}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# DFlash2 draft model (only downloaded when SPEC_ALGO=dflash2).
DRAFT_MODEL_ID="${DRAFT_MODEL_ID:-RadixArk/Qwen4-35B-A3B-Dflash2}"

MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"

# Absolute cache sizing (predictable footprint on a shared box).
# --mem-fraction-static is a fraction of the memory FREE AT STARTUP, so the KV/mamba pool
# SGLang auto-sizes depends on what else is loaded when this server boots (observed on
# this box: 895k tokens alone vs ~263k with qwen-image loaded). To make consumption
# absolute, pin the pool with --max-total-tokens (and optionally --max-mamba-cache-size);
# then the pool is a fixed size regardless of startup state, and mem-fraction only acts
# as a ceiling. Default 524288 tokens measured: main+draft KV + mamba slots ~= 5.1 GB
# (2026-12-05, NVFP4+DFlash2); a request is then limited to ~263k tokens of context.
# Raise it for more context/headroom, or set MAX_TOTAL_TOKENS="" to fall back to SGLang's
# free-memory sizing.
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS-524288}"
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE-}"

# OOM kill order on the Spark: qwen3-tts (+800) first, then qwen-image (+500),
# this container last. GPU allocations don't count toward a process's OOM score on
# unified memory, so without this the scheduler would be the biggest target.
# -900, not -1000: a runaway sglang can still be killed instead of freezing the box.
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:--900}"

# DGX Spark's docker GPU access is CDI-only (no `nvidia` runtime registered there).
# The sibling Qwen3.8 deploy uses `--gpus all` successfully on this box, so that stays
# the default; if this container can't see the GPU, set GPU_DOCKER_ARG yourself:
#   GPU_DOCKER_ARG="--device nvidia.com/gpu=all" ./start.sh
GPU_DOCKER_ARG="${GPU_DOCKER_ARG:---gpus all}"

# Speculative decoding mode: dflash2 (default), mtp, or none (no speculative decoding:
# no draft weights/KV/graphs, least memory, plain autoregressive decode).
SPEC_ALGO="${SPEC_ALGO:-dflash2}"
MTP_NUM_STEPS="${MTP_NUM_STEPS:-3}"
MTP_NUM_DRAFT_TOKENS="${MTP_NUM_DRAFT_TOKENS:-4}"

case "${SPEC_ALGO}" in
  dflash2|mtp|none) ;;
  *)
    echo "Unknown SPEC_ALGO='${SPEC_ALGO}' (expected: dflash2 | mtp | none)"
    exit 1
    ;;
esac

# Checkpoint precision: nvfp4 (default) or fp8 (original Qwen/Qwen4-35B-A3B-FP8).
# Cookbook DGX Spark recipes:
#   nvfp4: PLE table in GPU (--no-ple-offload-embedding), mem-fraction 0.65 for all strategies
#   fp8:   PLE table in unified RAM (no PLE flag), mem-fraction 0.60 (mtp) / 0.65 (dflash2)
QUANT="${QUANT:-nvfp4}"
PLE_ARGS=()
case "${QUANT}" in
  nvfp4)
    DEFAULT_MODEL_ID="RadixArk/Qwen4-35B-A3B-NVFP4"
    DEFAULT_MEM_FRACTION="0.65"
    PLE_ARGS=(--no-ple-offload-embedding)
    ;;
  fp8)
    DEFAULT_MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"
    if [[ "${SPEC_ALGO}" == "dflash2" ]]; then DEFAULT_MEM_FRACTION="0.65"; else DEFAULT_MEM_FRACTION="0.60"; fi
    ;;
  *)
    echo "Unknown QUANT='${QUANT}' (expected: nvfp4 | fp8)"
    exit 1
    ;;
esac
MODEL_ID="${MODEL_ID:-${DEFAULT_MODEL_ID}}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-${DEFAULT_MEM_FRACTION}}"

PID_FILE=".sglang.pid"
LOG_FILE=".sglang.log"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shared helper: evict_model_cache (frees model weights' page cache)
source "${WORK_DIR}/../lib/evict-model-cache.sh"
HF_HOME="${WORK_DIR}/.cache/huggingface"
CACHE_DIR="${WORK_DIR}/.cache/sglang-runtime"
READY_URL="http://127.0.0.1:${PORT}/health"

command -v docker >/dev/null 2>&1 || {
  echo "docker is not on PATH"
  exit 1
}

command -v curl >/dev/null 2>&1 || {
  echo "curl is not on PATH"
  exit 1
}

# JIT/compile caches that would otherwise live in the container's writable layer and
# vanish on every `docker rm`: FlashInfer kernels (~/.cache/flashinfer, nvcc-built for
# sm_121a), Triton kernels (TRITON_CACHE_DIR), plus anything else that writes under
# ~/.cache (DeepGEMM, torch extensions, ...). Mounting the whole ~/.cache catches those
# without tracking each tool's env var; the huggingface bind mount is nested on top.
HOME_CACHE_DIR="${CACHE_DIR}/home-cache"

mkdir -p "${HF_HOME}" "${CACHE_DIR}" "${HOME_CACHE_DIR}" "${CACHE_DIR}/triton"

if [[ ! -f "${WORK_DIR}/chat_template.jinja" ]]; then
  echo "Missing chat_template.jinja in ${WORK_DIR}"
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} is already running"
    echo "Log: ${LOG_FILE}"
    exit 0
  fi
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

# Note: --mem-fraction-static below is a ceiling only; the absolute pool size is
# pinned via --max-total-tokens, appended after the array below when set.
SGLANG_ARGS=(
  -m sglang.launch_server
  --model-path "${MODEL_ID}"
  --trust-remote-code
  --tp 1
  ${PLE_ARGS[@]+"${PLE_ARGS[@]}"}
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend flashinfer
  --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16
  --reasoning-parser qwen4
  --tool-call-parser qwen4
  --chat-template /workspace/chat_template.jinja
  --host "${HOST}"
  --port "${PORT}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
)

# Optional explicit cache pinning (only emit when set).
if [[ -n "${MAX_TOTAL_TOKENS}" ]]; then
  SGLANG_ARGS+=(--max-total-tokens "${MAX_TOTAL_TOKENS}")
fi
if [[ -n "${MAX_MAMBA_CACHE_SIZE}" ]]; then
  SGLANG_ARGS+=(--max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
fi

if [[ "${SPEC_ALGO}" == "mtp" ]]; then
  SGLANG_ARGS+=(
    --speculative-algorithm NEXTN
    --speculative-num-steps "${MTP_NUM_STEPS}"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "${MTP_NUM_DRAFT_TOKENS}"
  )
  SPEC_LABEL="MTP (NEXTN, steps=${MTP_NUM_STEPS}, draft-tokens=${MTP_NUM_DRAFT_TOKENS})"
elif [[ "${SPEC_ALGO}" == "none" ]]; then
  SPEC_LABEL="none (plain autoregressive decoding)"
else
  SGLANG_ARGS+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DRAFT_MODEL_ID}"
    --speculative-dflash-block-size 8
    --speculative-draft-kv-cache-dtype bf16
    --speculative-use-block-verification
  )
  SPEC_LABEL="DFlash2 (draft: ${DRAFT_MODEL_ID})"
fi

# Only pass HF env when set (an empty HF_TOKEN can confuse huggingface_hub).
# HF_HUB_DISABLE_XET=1 falls back to plain HTTP downloads: hf_xet can hang silently
# in containers (no traffic, no error) -- set it if the first boot sits at
# "will attempt download". Pre-downloading on the host also works, see README.
HF_ENV_ARGS=()
[[ -n "${HF_TOKEN:-}" ]] && HF_ENV_ARGS+=(-e "HF_TOKEN=${HF_TOKEN}")
[[ -n "${HF_HUB_DISABLE_XET:-}" ]] && HF_ENV_ARGS+=(-e "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}")

echo "Starting SGLang container for ${MODEL_ID} (Qwen4-35B-A3B ${QUANT})"
echo "Image: ${IMAGE}"
echo "Speculative decoding: ${SPEC_LABEL}"
if [[ "${SPEC_ALGO}" == "dflash2" ]]; then
  echo "NOTE: DFlash2 on the published lmsysorg/sglang:qwen4 image lacks the Qwen4 DFlash"
  echo "      hidden-state capture change -> draft + target run BF16 KV, not the default"
  echo "      FP4 KV. If boot fails, retry with: SPEC_ALGO=mtp ./start.sh"
fi
echo "Served model name: ${SERVED_MODEL_NAME}"
echo "Listening on ${HOST}:${PORT}"
echo "mem-fraction-static: ${MEM_FRACTION_STATIC} (ceiling)  max-total-tokens: ${MAX_TOTAL_TOKENS:-<auto>}  max-running-requests: ${MAX_RUNNING_REQUESTS}"
echo "Writing progress to ${LOG_FILE}"

cat >"${LOG_FILE}" <<EOF
[$(date -Is)] launching SGLang container (Qwen4-35B-A3B ${QUANT} + ${SPEC_LABEL})
EOF

# free page cache from every deploy's weights: it counts as used GPU memory on unified memory
evict_model_cache
docker run -d \
  --name "${CONTAINER_NAME}" \
  ${GPU_DOCKER_ARG} \
  --oom-score-adj "${OOM_SCORE_ADJ}" \
  --restart no \
  --memory 100g \
  --memory-swap 100g \
  --shm-size 16g \
  --network host \
  --ipc host \
  -e HF_HOME=/root/.cache/huggingface \
  ${HF_ENV_ARGS[@]+"${HF_ENV_ARGS[@]}"} \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TRITON_CACHE_DIR=/cache/triton \
  -v "${HOME_CACHE_DIR}:/root/.cache" \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  -v "${CACHE_DIR}:/cache" \
  -v "${WORK_DIR}/chat_template.jinja:/workspace/chat_template.jinja" \
  --entrypoint python3 \
  "${IMAGE}" \
  "${SGLANG_ARGS[@]}" \
  >/dev/null

container_id="$(docker inspect -f '{{.Id}}' "${CONTAINER_NAME}")"
echo "${container_id}" > "${PID_FILE}"
echo "Spawned container ${CONTAINER_NAME} (${container_id})"

log_follow_pid=""
cleanup() {
  if [[ -n "${log_follow_pid}" ]] && kill -0 "${log_follow_pid}" 2>/dev/null; then
    kill "${log_follow_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

(docker logs -f "${CONTAINER_NAME}" >> "${LOG_FILE}" 2>&1) &
log_follow_pid=$!

echo "Waiting for HTTP readiness at ${READY_URL} (first boot takes a while: weight load + CUDA graph capture)"
until curl -fsS "${READY_URL}" >/dev/null 2>&1; do
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "SGLang container exited before becoming ready"
    tail -n 200 "${LOG_FILE}" || true
    exit 1
  fi
  echo "  still starting..."
  sleep 5
done

# weights loaded, server up: drop this deploy's page cache
evict_model_cache "${HF_HOME}"
echo "SGLang is ready"
echo "OpenAI base URL: http://${HOST}:${PORT}/v1"
