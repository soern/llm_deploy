#!/usr/bin/env bash
set -euo pipefail

# Stop the Jetson Orin Nano llama-server container for ccore/Qwen3.5-4B-3D-Coder.
# Usage: ./stop.sh

CONTAINER_NAME="${CONTAINER_NAME:-llama-qwen3.5-4b-3d-coder-jetson}"

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Stopping ${CONTAINER_NAME}..."
  docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  echo "Container ${CONTAINER_NAME} stopped."
else
  echo "Container ${CONTAINER_NAME} is not running."
fi
