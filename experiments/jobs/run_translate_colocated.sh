#!/bin/bash
#SBATCH --job-name=translate-colocated
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=8:00:00
#SBATCH --output=logs_vllm/%x.%j.out

set -uo pipefail

MODEL="${MODEL:-Infomaniak-AI/vllm-translategemma-27b-it}"
PORT="${PORT:-8081}"
SERVED_NAME="translategemma"
API_BASE="http://localhost:${PORT}/v1"
LIMIT="${LIMIT:-1000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"

ALL_CODES=(ar de fr es ja cs id tl ceb sw yo)
ALL_NAMES=(Arabic German French Spanish Japanese Czech Indonesian Tagalog Cebuano Swahili Yoruba)
# DATA="ljvmiranda921/gsd-seed-english"  # original full English seed pool
DATA="ljvmiranda921/gsd-seed-humaneval"

REQUESTED=("$@")
CODES=()
NAMES=()
for i in "${!ALL_CODES[@]}"; do
    if [[ ${#REQUESTED[@]} -eq 0 || " ${REQUESTED[*]} " == *" ${ALL_CODES[$i]} "* ]]; then
        CODES+=("${ALL_CODES[$i]}")
        NAMES+=("${ALL_NAMES[$i]}")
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
for i in "${!CODES[@]}"; do
    python -m scripts.synthesize_with_translate_baseline \
        --model "openai/${SERVED_NAME}" \
        --api_base "$API_BASE" \
        --target_language "${CODES[$i]}" \
        --seed_dataset "$DATA" \
        --input_config "${NAMES[$i]}" \
        --message_column "message" \
        --batch_size "$BATCH_SIZE" \
        --shuffle \
        --limit "$LIMIT" \
        --max_concurrency "$MAX_CONCURRENCY" \
        --output_path "outputs/baseline-translate-${NAMES[$i]}.jsonl" \
        --push_to_hub "ljvmiranda921/gsd-translate-${NAMES[$i]}" \
        --append \
        > "logs/translate-${NAMES[$i]}.log" 2>&1 &
    client_pids+=($!)
done

wait "${client_pids[@]}"
echo "All languages done."
