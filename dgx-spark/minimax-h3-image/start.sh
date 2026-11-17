#!/usr/bin/env bash
set -euo pipefail

# MiniMax-H3-Image (NVFP4) image-generation server launch script for the DGX
# Spark (GB10, ARM64, sm_121a) box that already hosts vLLM. Builds the image
# from this directory's Dockerfile (nvcr.io/nvidia/pytorch base + ComfyUI - no
# public image exists for this stack) and runs it alongside vLLM, sharing the
# GPU.
#
# Structured like deploy/dgx-spark/qwen-image-2.1/start.sh: named container,
# host networking, host-side cache bind mount, PID/log files next to this
# script, readiness poll with an exited-container check.
#
# Drop-in replacement for the Qwen-Image / FLUX.2-klein services on the same
# host port (default 8002). Serves MiniMax-H3-Image (33B DiT, 6 fixed steps, no
# CFG) with a community NVFP4 DiT and Comfy-Org's NVFP4-AWQ Qwen3-VL-32B text
# encoder, through ComfyUI (the NVFP4 files only exist in ComfyUI's format).
#
# NO_CACHE=1 rebuilds without Docker's layer cache. COMFYUI_REF=<tag> builds a
# different ComfyUI (needs >= v0.44.0 for MiniMax-H3-Image).

IMAGE="minimax-h3-image:local"
CONTAINER_NAME="minimax-h3-image"
HOST="0.0.0.0"
PORT="${MINIMAX_IMAGE_PORT:-8002}"
PID_FILE=".minimax-image.pid"
LOG_FILE=".minimax-image.log"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# page-cache eviction helper (defines evict_model_cache)
source "${WORK_DIR}/../lib/evict-model-cache.sh"
HF_HOME="${WORK_DIR}/.cache/huggingface"
READY_URL="http://127.0.0.1:${PORT}/health"

IMAGE_MODEL_ID="${IMAGE_MODEL_ID:-MiniMaxAI/MiniMax-H3-Image}"
NO_CACHE="${NO_CACHE:-0}"
COMFYUI_REF="${COMFYUI_REF:-v0.45.0}"
# Weights (~30 GB total on first start). The DiT is a third-party NVFP4
# quantization; LSDJesus/MiniMax-H3-Image-fp8-nvfp4 with
# DIT_FILE=minimax_h3_image_pruned_nvfp4.safetensors is the other candidate.
DIT_REPO="${DIT_REPO:-BennyDaBall/MiniMax-H3-Image-ComfyUI-NVFP4}"
DIT_FILE="${DIT_FILE:-diffusion_models/MiniMax-H3-Image-ComfyUI-NVFP4.safetensors}"
TEXT_ENCODER_REPO="${TEXT_ENCODER_REPO:-Comfy-Org/MiniMax-H3-Image}"
# NVFP4-AWQ: 15.7 GB. text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
# (27.1 GB) is the higher-precision drop-in.
TEXT_ENCODER_FILE="${TEXT_ENCODER_FILE:-text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors}"
VAE_REPO="${VAE_REPO:-Comfy-Org/MiniMax-H3-Image}"
VAE_FILE="${VAE_FILE:-vae/minimax_h3_image_vae_fp16.safetensors}"
VERIFY_SHA256="${VERIFY_SHA256:-1}"
# The model is tuned for ~16 MP (4096x4096) and works from ~4 MP up to ~20 MP.
# Default 2048x2048 (4 MP) is the cheap end of that range; smaller requests are
# sampled at MIN_GENERATION_AREA and resized down to the size asked for.
DEFAULT_SIZE="${DEFAULT_SIZE:-2048x2048}"
MIN_GENERATION_AREA="${MIN_GENERATION_AREA:-4194304}"
MAX_PIXELS="${MAX_PIXELS:-20000000}"
EDIT_TARGET_PIXELS="${EDIT_TARGET_PIXELS:-4194304}"
MAX_EDIT_LONG_EDGE="${MAX_EDIT_LONG_EDGE:-4096}"
MAX_EDIT_IMAGES="${MAX_EDIT_IMAGES:-8}"
# Passed to ComfyUI's main.py. --use-ck-attention is what the NVFP4 DiT's model
# card was benchmarked with.
COMFY_EXTRA_ARGS="${COMFY_EXTRA_ARGS:---use-ck-attention}"
FREE_AFTER_REQUEST="${FREE_AFTER_REQUEST:-1}"
GENERATION_TIMEOUT="${GENERATION_TIMEOUT:-1800}"
# Size-aware admission (see README): a request needs
#   ADMISSION_BASE_MB + (output_MP + n_refs x ADMISSION_REF_MP) x ADMISSION_MB_PER_MP
# of the host's MemAvailable; otherwise it waits up to ADMISSION_WAIT_SECONDS,
# then 503 naming the largest size that fits. These are ESTIMATES (not yet
# measured on this box); tune them from the first real runs.
ADMISSION_MB_PER_MP="${ADMISSION_MB_PER_MP:-1200}"
ADMISSION_BASE_MB="${ADMISSION_BASE_MB:-3000}"
ADMISSION_REF_MP="${ADMISSION_REF_MP:-1.0}"
ADMISSION_WAIT_SECONDS="${ADMISSION_WAIT_SECONDS:-60}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# OOM kill order on the Spark: qwen3-tts (+800) first, then this container
# (+500), sglang (-900) last - rather than dbus/systemd or the LLM.
OOM_SCORE_ADJ="${OOM_SCORE_ADJ:-500}"
# Restart after a crash, but at most twice: an OOM-killed server that comes
# straight back reloads ~30 GB into a box that is already short of memory.
# Not restarted after a reboot or `docker stop` - start it again by hand.
RESTART_POLICY="${RESTART_POLICY:-on-failure:2}"

command -v docker >/dev/null 2>&1 || {
  echo "docker is not on PATH"
  exit 1
}

command -v curl >/dev/null 2>&1 || {
  echo "curl is not on PATH"
  exit 1
}

mkdir -p "${HF_HOME}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} is already running"
    echo "Log: ${LOG_FILE}"
    exit 0
  fi
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

echo "Building ${IMAGE} from ${WORK_DIR} (ComfyUI ${COMFYUI_REF})"
build_args=(--build-arg "COMFYUI_REF=${COMFYUI_REF}")
if [[ "${NO_CACHE}" == "1" ]]; then
  build_args+=(--no-cache)
fi
docker build "${build_args[@]}" -t "${IMAGE}" "${WORK_DIR}"

echo "Starting MiniMax-H3-Image container for ${IMAGE_MODEL_ID}"
echo "DiT: ${DIT_REPO}/${DIT_FILE}"
echo "Text encoder: ${TEXT_ENCODER_REPO}/${TEXT_ENCODER_FILE}, VAE: ${VAE_REPO}/${VAE_FILE}"
echo "Default size: ${DEFAULT_SIZE} (min generation area ${MIN_GENERATION_AREA}), ComfyUI args: ${COMFY_EXTRA_ARGS}"
echo "Admission: ${ADMISSION_BASE_MB} MB + ${ADMISSION_MB_PER_MP} MB/MP (output + ${ADMISSION_REF_MP} MP per reference; wait ${ADMISSION_WAIT_SECONDS}s), oom_score_adj: ${OOM_SCORE_ADJ}"
echo "Listening on ${HOST}:${PORT}"
echo "Writing progress to ${LOG_FILE}"

cat >"${LOG_FILE}" <<EOF
[$(date -Is)] launching minimax-h3-image container
EOF

# free page cache from every deploy's weights: it counts as used GPU memory on unified memory
evict_model_cache

docker run -d \
  --name "${CONTAINER_NAME}" \
  --network host \
  --ipc host \
  --gpus all \
  --oom-score-adj "${OOM_SCORE_ADJ}" \
  --restart "${RESTART_POLICY}" \
  -e IMAGE_MODEL_ID="${IMAGE_MODEL_ID}" \
  -e DIT_REPO="${DIT_REPO}" \
  -e DIT_FILE="${DIT_FILE}" \
  -e TEXT_ENCODER_REPO="${TEXT_ENCODER_REPO}" \
  -e TEXT_ENCODER_FILE="${TEXT_ENCODER_FILE}" \
  -e VAE_REPO="${VAE_REPO}" \
  -e VAE_FILE="${VAE_FILE}" \
  -e VERIFY_SHA256="${VERIFY_SHA256}" \
  -e DEFAULT_SIZE="${DEFAULT_SIZE}" \
  -e MIN_GENERATION_AREA="${MIN_GENERATION_AREA}" \
  -e MAX_PIXELS="${MAX_PIXELS}" \
  -e EDIT_TARGET_PIXELS="${EDIT_TARGET_PIXELS}" \
  -e MAX_EDIT_LONG_EDGE="${MAX_EDIT_LONG_EDGE}" \
  -e MAX_EDIT_IMAGES="${MAX_EDIT_IMAGES}" \
  -e COMFY_EXTRA_ARGS="${COMFY_EXTRA_ARGS}" \
  -e FREE_AFTER_REQUEST="${FREE_AFTER_REQUEST}" \
  -e GENERATION_TIMEOUT="${GENERATION_TIMEOUT}" \
  -e ADMISSION_MB_PER_MP="${ADMISSION_MB_PER_MP}" \
  -e ADMISSION_BASE_MB="${ADMISSION_BASE_MB}" \
  -e ADMISSION_REF_MP="${ADMISSION_REF_MP}" \
  -e ADMISSION_WAIT_SECONDS="${ADMISSION_WAIT_SECONDS}" \
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}" \
  -e PORT="${PORT}" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HF_HOME=/root/.cache/huggingface \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  "${IMAGE}" \
  >/dev/null

container_id="$(docker inspect -f '{{.Id}}' "${CONTAINER_NAME}")"
echo "${container_id}" > "${PID_FILE}"
echo "Spawned container ${CONTAINER_NAME} (${container_id})"

log_follow_pid=""
cleanup() {
  if [[ -n "${log_follow_pid}" ]] && kill -0 "${log_follow_pid}" 2>/dev/null; then
    kill "${log_follow_pid}"
  fi
}
trap cleanup EXIT

(docker logs -f "${CONTAINER_NAME}" >> "${LOG_FILE}" 2>&1) &
log_follow_pid=$!

echo "Waiting for HTTP readiness at ${READY_URL}"
echo "(first run downloads ~30GB: 12.5GB NVFP4 DiT + 15.7GB NVFP4 text encoder + 1.2GB VAE - this can take a while;"
echo " the model itself is loaded into GPU memory on the first request)"
until curl -fsS "${READY_URL}" >/dev/null 2>&1; do
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "minimax-h3-image container exited before becoming ready"
    tail -n 200 "${LOG_FILE}" || true
    exit 1
  fi
  echo "  still starting..."
  sleep 10
done

# server is up: drop this deploy's weight files from the page cache
evict_model_cache "${HF_HOME}"

echo "minimax-h3-image is ready"
echo "OpenAI-shaped base URL: http://${HOST}:${PORT}/v1"
