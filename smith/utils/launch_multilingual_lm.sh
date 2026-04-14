#!/usr/bin/env bash
# Launch a multilingual LM via vLLM Docker.
# Usage: bash smith/utils/launch_multilingual_lm.sh [MODEL] [PORT]
#   MODEL  HuggingFace model ID (default: google/gemma-3-27b-it)
#   PORT   Port to bind (default: 8082)

set -euo pipefail

MODEL="${1:-google/gemma-3-27b-it}"
PORT="${2:-8082}"
CONTAINER_NAME="smith-multilingual-lm"

echo "Launching multilingual LM: ${MODEL} on port ${PORT}"

docker run -itd --name "${CONTAINER_NAME}" \
    --ipc=host \
    --network host \
    --shm-size 16G \
    --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:v0.14.1-cu130 \
        "${MODEL}" \
        --served-model-name multilingual-lm \
        --gpu-memory-utilization 0.8 \
        --host 0.0.0.0 \
        --port "${PORT}"

echo "Container '${CONTAINER_NAME}' started."
echo "Set these env vars to connect:"
echo "  export SMITH_MULTILINGUAL_MODEL=openai/multilingual-lm"
echo "  export SMITH_MULTILINGUAL_API_BASE=http://localhost:${PORT}/v1"
