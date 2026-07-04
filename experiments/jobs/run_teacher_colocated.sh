#!/bin/bash
#SBATCH --job-name=teacher-colocated
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=8:00:00
#SBATCH --output=logs_vllm/%x.%j.out

set -uo pipefail

MODEL="${MODEL:-google/gemma-3-27b-it}"
PORT="${PORT:-8082}"
SERVED_NAME="gemma3"
API_BASE="http://localhost:${PORT}/v1"
MAX_TURNS="${MAX_TURNS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"

ALL_NAMES=(Arabic German French Spanish Japanese Czech Indonesian Tagalog Cebuano Swahili Yoruba)
DATA="ljvmiranda921/gsd-seed-humaneval"

REQUESTED=("$@")
NAMES=()
for name in "${ALL_NAMES[@]}"; do
    if [[ ${#REQUESTED[@]} -eq 0 || " ${REQUESTED[*]} " == *" ${name} "* ]]; then
        NAMES+=("$name")
    fi
done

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

srun --nodes=1 --gpus=2 --cpus-per-task 72 --ntasks-per-node 1 \
    vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --config experiments/vllm_serve_config.yaml \
    --host 0.0.0.0 --port "$PORT" \
    --max-num-seqs 256 --max-model-len 8192 \
    --gpu-memory-utilization 0.92 --tensor_parallel_size=2 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null' EXIT

echo "Waiting for ${SERVED_NAME} to come up..."
for _ in $(seq 1 180); do
    if curl -sf "${API_BASE}/models" | grep -q "$SERVED_NAME"; then
        echo "Server is up."
        break
    fi
    sleep 10
done

client_pids=()
for name in "${NAMES[@]}"; do
    python -m scripts.synthesize_with_teacher \
        --model "openai/${SERVED_NAME}" \
        --api_base "$API_BASE" \
        --language "$name" \
        --seed_dataset "$DATA" \
        --input_config "$name" \
        --prompt_column "prompt" \
        --max_turns "$MAX_TURNS" \
        --temperature "$TEMPERATURE" \
        --batch_size "$BATCH_SIZE" \
        --max_concurrency "$MAX_CONCURRENCY" \
        --output_path "outputs/humaneval-teacher-${name}.jsonl" \
        --push_to_hub "ljvmiranda921/gsd-teacher-${name}" \
        --append \
        > "logs/teacher-${name}.log" 2>&1 &
    client_pids+=($!)
done

wait "${client_pids[@]}"
echo "All languages done."
