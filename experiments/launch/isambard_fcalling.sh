#!/bin/bash
#SBATCH --job-name=main-vllm
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=4:00:00
#SBATCH --exclusive
#SBATCH --output=logs_vllm/%x.%j.out

MODEL="Qwen/Qwen3-32B"
SERVED_NAME="qwen3-32b"
PORT="${3:-8000}"

mkdir -p logs_vllm

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface
if [[ -z "${HF_TOKEN:-}" && -f .env ]]; then
    export HF_TOKEN=$(grep -E '^HF_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
fi

export YAML_CONFIG="experiments/vllm_serve_config.yaml"
export TENSOR_PARALLELISM_SIZE=4
export SERVER_ADDRESS=$(dig +short ${HOSTNAME}-hsn0)
echo "SERVING ${MODEL} as '${SERVED_NAME}' on ${HOSTNAME}:${PORT} (TP=${TENSOR_PARALLELISM_SIZE})"
echo "OPENAI_API_BASE=http://${SERVER_ADDRESS}:${PORT}/v1"

mkdir -p endpoints
cat > endpoints/main-lm.env <<EOF
export OPENAI_API_BASE=http://${SERVER_ADDRESS}:${PORT}/v1
export OPENAI_API_KEY=dummy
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
    --max-model-len 40960 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --tensor_parallel_size=$TENSOR_PARALLELISM_SIZE