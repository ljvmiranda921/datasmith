#!/usr/bin/env bash
# Launch a translation model via vLLM Docker.
# Usage: bash smith/utils/launch_translate_lm.sh [MODEL] [PORT]
#   MODEL  HuggingFace model ID (default: Infomaniak-AI/vllm-translategemma-27b-it)
#   PORT   Port to bind (default: 8081)

set -euo pipefail

MODEL="${1:-Infomaniak-AI/vllm-translategemma-27b-it}"
PORT="${2:-8081}"
CONTAINER_NAME="smith-translate-lm"

echo "Launching translation model: ${MODEL} on port ${PORT}"

docker run -itd --name "${CONTAINER_NAME}" \
    --ipc=host \
    --network host \
    --shm-size 16G \
    --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:v0.14.1-cu130 \
        "${MODEL}" \
        --served-model-name translategemma \
        --gpu-memory-utilization 0.8 \
        --host 0.0.0.0 \
        --port "${PORT}"

echo "Container '${CONTAINER_NAME}' started."
echo "Set these env vars to connect:"
echo "  export SMITH_TRANSLATION_MODEL=openai/translategemma"
echo "  export SMITH_TRANSLATION_API_BASE=http://localhost:${PORT}/v1"
