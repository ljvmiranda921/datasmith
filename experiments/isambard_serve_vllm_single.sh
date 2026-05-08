#!/bin/bash
#SBATCH --job-name=vllm-serve
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=4:00:00
#SBATCH --exclusive
#SBATCH --output=logs_vllm/%x.%j.out

# Serve any HuggingFace model on Isambard (single node, 4 GPUs).
# Usage: sbatch isambard_serve_vllm_single.sh <MODEL> [SERVED_NAME] [PORT]
#   MODEL         HuggingFace model ID (required, e.g., google/gemma-3-27b-it)
#   SERVED_NAME   Name to expose via the API (default: same as MODEL)
#   PORT          Port to bind (default: 8000)

if [ -z "$1" ]; then
    echo "Error: MODEL is required."
    echo "Usage: sbatch $0 <MODEL> [SERVED_NAME] [PORT]"
    exit 1
fi

MODEL="Qwen/Qwen3-32B"
SERVED_NAME="qwen3-32b"
PORT="${3:-8000}"

mkdir -p logs_vllm

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface

export YAML_CONFIG="experiments/vllm_serve_config.yaml"
export TENSOR_PARALLELISM_SIZE=4
export SERVER_ADDRESS=$(dig +short ${HOSTNAME}-hsn0)
echo "SERVING ${MODEL} as '${SERVED_NAME}' on ${HOSTNAME}:${PORT} (TP=${TENSOR_PARALLELISM_SIZE})"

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
    --max-model-len 40960 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --tensor_parallel_size=$TENSOR_PARALLELISM_SIZE