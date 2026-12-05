#!/usr/bin/env bash
set -euo pipefail

# llama.cpp `llama-server` launch script for ccore/Qwen3.5-4B-3D-Coder on an
# NVIDIA DGX Spark (GB10, arm64, CUDA 13). Fine-tune of Qwen/Qwen3.5-4B with
# a focus on Three.js / 3D scene generation. See README.md for model details,
# MTP caveats, and sizing.
#
# Plain `docker run` against the official upstream multi-arch image
# (ghcr.io/ggml-org/llama.cpp:server-cuda13, linux/arm64 included) -- no
# custom image build, no sudo; same pattern as the sibling llama.cpp deploys.
#
# Port 8011 by default (the Spark's other LLM deploys sit on 8000/8004/8006/8010).
# start.sh refuses to start if the port is already bound.
#
# MTP: Qwen3.5-4B ships one built-in MTP layer (blk.32.nextn.*); llama.cpp
# supports it via --spec-type draft-mtp (PR #22673, May 2026). No separate
# draft model needed. The ccore fine-tune's GGUF should contain the MTP layer
# (built from the full FP16 weights); the model card warns MTP may misbehave
# in LM Studio -- test MTP=1 vs MTP=0 before relying on it.

MODEL_REPO="${MODEL_REPO:-ccore/Qwen3.5-4B-3D-Coder}"
# Q8_0 (4.2GB) is the near-lossless default. Q4_K_M (2.7GB) is smaller and a
# bit faster; both are available in the HF repo.
MODEL_FILE="${MODEL_FILE:-Qwen3.5-4B-3D-Coder-Q8_0.gguf}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.5-4b-3d-coder}"
IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda13}"
CONTAINER_NAME="${CONTAINER_NAME:-llama-qwen3.5-4b-3d-coder-spark}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8011}"
# 262144 native context; 131072 as a sensible default (matches other deploys).
CTX_SIZE="${CTX_SIZE:-131072}"
PARALLEL="${PARALLEL:-4}"
CACHE_TYPE="${CACHE_TYPE:-f16}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"
# Model-card sampling defaults: temp 0.6, top_p 0.95, top_k 20, rep 1.0.
# A request's own sampling params override these.
TEMP="${TEMP:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"

# MTP draft tokens per step, from the model's own MTP layer (no separate
# drafter file). Each draft token re-reads the tied 248K-vocab lm_head
# (~0.5GB) plus the MTP layer, ~20-25% of a full step, so 2-3 is the estimated
# optimum; measure 0-3 on the Spark. 0 = off.
#
# CAVEAT: the model card (LM Studio note) warns MTP may produce degraded
# output for this specific fine-tune. Test with MTP=1 vs MTP=0 before
# relying on it in production.
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-3}"

# Qwen3.5 thinks before answering by default. 1 = on, 0 = answer directly
# (requests can still override via chat_template_kwargs.enable_thinking).
THINKING="${THINKING:-1}"

# The sibling deploys use --gpus all on this box. If the container can't see
# the GPU on a CDI-only DGX OS setup:
#   GPU_DOCKER_ARG="--device nvidia.com/gpu=all" ./start.sh
GPU_DOCKER_ARG="${GPU_DOCKER_ARG:---gpus all}"

PID_FILE=".llama.pid"
LOG_FILE=".llama.log"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shared helper: evict_model_cache (frees model weights' page cache)
source "${WORK_DIR}/../lib/evict-model-cache.sh"
MODELS_DIR="${WORK_DIR}/.models"
MODEL_PATH="${MODELS_DIR}/${MODEL_FILE}"
MODEL_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}"
READY_URL="http://127.0.0.1:${PORT}/health"

cd "${WORK_DIR}"

case "${THINKING}" in
  0|1) ;;
  *)
    echo "THINKING must be 0 or 1, got '${THINKING}'"
    exit 1
    ;;
esac

if ! [[ "${NUM_SPECULATIVE_TOKENS}" =~ ^[0-9]+$ ]]; then
  echo "NUM_SPECULATIVE_TOKENS must be a number >= 0, got '${NUM_SPECULATIVE_TOKENS}'"
  exit 1
fi

command -v docker >/dev/null 2>&1 || { echo "docker is not on PATH"; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "curl is not on PATH"; exit 1; }

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} is already running"
    echo "Log: ${LOG_FILE}"
    exit 0
  fi
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

# With --network host a bound port fails inside the container with a
# confusing log; catch it here.
if command -v ss >/dev/null 2>&1 && ss -H -ltn "sport = :${PORT}" | grep -q .; then
  echo "Port ${PORT} is already in use on this host:"
  ss -H -ltnp "sport = :${PORT}" || true
  echo "Stop the other service or pick another port: PORT=<n> ./start.sh"
  exit 1
fi

# MTP version check: the floating :server-cuda13 tag should include Qwen3.5
# MTP support (--spec-type draft-mtp, PR #22673, May 2026). If it doesn't,
# start without MTP instead of failing.
if (( NUM_SPECULATIVE_TOKENS > 0 )); then
  if ! docker run --rm ${GPU_DOCKER_ARG} "${IMAGE}" --help 2>&1 | grep -q 'draft-mtp'; then
    echo "WARNING: ${IMAGE} has no --spec-type draft-mtp support."
    echo "Starting without MTP. To use MTP, update the image or set IMAGE=<newer tag>."
    NUM_SPECULATIVE_TOKENS=0
  fi
fi

mkdir -p "${MODELS_DIR}"
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Downloading ${MODEL_URL}"
  auth_args=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  curl -fL --retry 5 -C - "${auth_args[@]}" \
    -o "${MODEL_PATH}.part" "${MODEL_URL}"
  mv "${MODEL_PATH}.part" "${MODEL_PATH}"
fi

echo "Pulling ${IMAGE} (no-op if current)"
docker pull "${IMAGE}" >/dev/null

MTP_LABEL="off"
if (( NUM_SPECULATIVE_TOKENS > 0 )); then
  MTP_LABEL="on (draft-mtp, ${NUM_SPECULATIVE_TOKENS} draft tokens)"
fi

echo "Starting llama-server container (DGX Spark, CUDA) for ${MODEL_FILE}"
echo "Image: ${IMAGE}"
echo "Served model name: ${SERVED_MODEL_NAME}"
echo "Context: ${CTX_SIZE} tokens total, KV cache ${CACHE_TYPE}, ${PARALLEL} slot(s), batch ${BATCH_SIZE}/${UBATCH_SIZE}"
echo "MTP: ${MTP_LABEL}"
echo "Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} repeat_penalty=${REPEAT_PENALTY}"
echo "Thinking: $([[ "${THINKING}" == "1" ]] && echo on || echo off)"
echo "Listening on ${HOST}:${PORT}"
echo "Writing progress to ${LOG_FILE}"

cat >"${LOG_FILE}" <<LOGEOF
[$(date -Is)] launching llama-server container (DGX Spark, ${MODEL_FILE}, mtp=${MTP_LABEL}, thinking=${THINKING})
LOGEOF

LLAMA_ARGS=(
  --model "/models/${MODEL_FILE}"
  --alias "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --n-gpu-layers 999
  --ctx-size "${CTX_SIZE}"
  --parallel "${PARALLEL}"
  --batch-size "${BATCH_SIZE}"
  --ubatch-size "${UBATCH_SIZE}"
  --flash-attn on
  --cache-type-k "${CACHE_TYPE}"
  --cache-type-v "${CACHE_TYPE}"
  --temp "${TEMP}"
  --top-p "${TOP_P}"
  --top-k "${TOP_K}"
  --repeat-penalty "${REPEAT_PENALTY}"
  --reasoning "$([[ "${THINKING}" == "1" ]] && echo on || echo off)"
  # Use the GGUF's own chat template, required for OpenAI tool calls.
  --jinja
)

if (( NUM_SPECULATIVE_TOKENS > 0 )); then
  # No separate draft model: the MTP context runs on the main model's weights
  # (blk.32.nextn.*). Supported by llama.cpp --spec-type draft-mtp since
  # May 2026 (PR #22673).
  LLAMA_ARGS+=(
    --spec-type draft-mtp
    --spec-draft-n-max "${NUM_SPECULATIVE_TOKENS}"
  )
fi

# free page cache from every deploy's weights: it counts as used GPU memory on unified memory
evict_model_cache
docker run -d \
  --name "${CONTAINER_NAME}" \
  ${GPU_DOCKER_ARG} \
  --network host \
  --ipc host \
  -v "${MODELS_DIR}:/models:ro" \
  "${IMAGE}" \
  "${LLAMA_ARGS[@]}" \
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

echo "Waiting for model load at ${READY_URL}"
until curl -fsS "${READY_URL}" >/dev/null 2>&1; do
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "llama-server container exited before becoming ready"
    tail -n 200 "${LOG_FILE}" || true
    exit 1
  fi
  echo "  still starting..."
  sleep 2
done

# Fail loudly if it silently fell back to CPU (e.g. image without GB10 kernels).
if docker logs "${CONTAINER_NAME}" 2>&1 | grep -qE 'offloaded [1-9][0-9]*/[0-9]+ layers to GPU'; then
  docker logs "${CONTAINER_NAME}" 2>&1 | grep -E 'CUDA devices|Device 0|offloaded .* layers to GPU' || true
else
  echo "WARNING: no layers were offloaded to the GPU -- inference is running on CPU."
  echo "Check 'docker logs ${CONTAINER_NAME} | grep -i cuda' and README.md Troubleshooting."
fi

# weights loaded, server up: drop this deploy's page cache
evict_model_cache "${MODELS_DIR}"
echo "llama-server is ready"
echo "OpenAI base URL: http://${HOST}:${PORT}/v1"
echo "Set config/agent.yaml: backend: \"vllm\", vllm.host: \"http://<spark>:${PORT}\", vllm.model: \"${SERVED_MODEL_NAME}\", vllm.options.context_window: $(( CTX_SIZE / PARALLEL ))"
