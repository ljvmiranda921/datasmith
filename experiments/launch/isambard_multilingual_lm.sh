#!/bin/bash
#SBATCH --job-name=multilingual-lm
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=4:00:00
#SBATCH --exclusive
#SBATCH --output=logs_vllm/%x.%j.out

# Launch a multilingual LM via vLLM on Isambard (single node, 4 GPUs).
# Usage: sbatch experiments/launch/isambard_multilingual_lm.sh [MODEL] [PORT]
#   MODEL  HuggingFace model ID (default: google/gemma-3-27b-it)
#   PORT   Port to bind (default: 8082)

MODEL="${1:-google/gemma-3-27b-it}"
PORT="${2:-8082}"
SERVED_NAME="multilingual-lm"

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface
if [[ -z "${HF_TOKEN:-}" && -f .env ]]; then
    export HF_TOKEN=$(grep -E '^HF_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
fi

export YAML_CONFIG="experiments/vllm_serve_config.yaml"
export TENSOR_PARALLELISM_SIZE=4
export SERVER_ADDRESS=$(dig +short ${HOSTNAME}-hsn0)
echo "SERVING ${MODEL} as '${SERVED_NAME}' on ${HOSTNAME}:${PORT} (TP=${TENSOR_PARALLELISM_SIZE})"
echo "SMITH_MULTILINGUAL_API_BASE=http://${SERVER_ADDRESS}:${PORT}/v1"

mkdir -p endpoints
cat > endpoints/${SERVED_NAME}.env <<EOF
export SMITH_MULTILINGUAL_API_BASE=http://${SERVER_ADDRESS}:${PORT}/v1
export SMITH_MULTILINGUAL_MODEL=openai/${SERVED_NAME}
EOF

module reset
module load brics/nccl
module list

# export CC=gcc
# export CXX=g++

srun \
    --nodes=$SLURM_NNODES \
    --gpus=$SLURM_GPUS \
    --cpus-per-task 72 \
    --ntasks-per-node 1 \
    vllm serve $MODEL \
    --served-model-name $SERVED_NAME \
    --config $YAML_CONFIG \
    --host 0.0.0.0 \
    --port $PORT \
    --max-num-seqs 256 \
    --tensor_parallel_size=$TENSOR_PARALLELISM_SIZE
