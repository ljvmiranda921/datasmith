#!/bin/bash
#SBATCH --job-name=teacher-array
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --array=0-10
#SBATCH --output=logs_vllm/%x.%A_%a.out

set -uo pipefail

MODEL="${MODEL:-google/gemma-3-27b-it}"
SERVED_NAME="gemma3"
PORT=$((8082 + ${SLURM_ARRAY_TASK_ID:-0}))
API_BASE="http://localhost:${PORT}/v1"
MAX_TURNS="${MAX_TURNS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"

ALL_NAMES=(Arabic German French Spanish Japanese Czech Indonesian Tagalog Cebuano Swahili Yoruba)
LANGUAGE="${ALL_NAMES[${SLURM_ARRAY_TASK_ID:-0}]}"
DATA="ljvmiranda921/gsd-seed-humaneval"

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface
export HF_HUB_CACHE=$PROJECTDIR/ljvm2/hf_hub
export VLLM_CACHE_ROOT=$PROJECTDIR/ljvm2/vllm
export TMPDIR=$PROJECTDIR/ljvm2/tmp
mkdir -p logs outputs "$TMPDIR"
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi

module reset
module load brics/nccl

srun --nodes=1 --gpus=1 --cpus-per-task 72 --ntasks-per-node 1 \
    vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --config experiments/vllm_serve_config.yaml \
    --host 0.0.0.0 --port "$PORT" \
    --max-num-seqs 256 --max-model-len 8192 \
    --gpu-memory-utilization 0.92 --tensor_parallel_size=1 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null' EXIT

echo "Waiting for ${SERVED_NAME} (${LANGUAGE}) to come up on port ${PORT}..."
for _ in $(seq 1 180); do
    if curl -sf "${API_BASE}/models" | grep -q "$SERVED_NAME"; then
        echo "Server is up."
        break
    fi
    sleep 10
done

python -m scripts.synthesize_with_teacher \
    --model "openai/${SERVED_NAME}" \
    --api_base "$API_BASE" \
    --language "$LANGUAGE" \
    --seed_dataset "$DATA" \
    --input_config "$LANGUAGE" \
    --prompt_column "prompt" \
    --max_turns "$MAX_TURNS" \
    --temperature "$TEMPERATURE" \
    --batch_size "$BATCH_SIZE" \
    --max_concurrency "$MAX_CONCURRENCY" \
    --output_path "outputs/humaneval-teacher-${LANGUAGE}.jsonl" \
    --push_to_hub "ljvmiranda921/gsd-teacher-${LANGUAGE}" \
    --append

echo "${LANGUAGE} done."
