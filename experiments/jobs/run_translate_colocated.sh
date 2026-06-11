#!/bin/bash
#SBATCH --job-name=translate-colocated
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=8:00:00
#SBATCH --output=logs_vllm/%x.%j.out

# Translate baseline on a single allocation: serve TranslateGemma on this node and drive
# every language against it from the same node, so no GPUs are wasted on idle HTTP clients.
# Usage: sbatch experiments/jobs/run_translate_colocated.sh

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
DATA="ljvmiranda921/gsd-seed-english"

# Languages to translate: pass ISO codes as arguments (e.g. id tl ceb sw yo), else all.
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
if [[ -z "${HF_TOKEN:-}" && -f .env ]]; then
    export HF_TOKEN=$(grep -E '^HF_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
fi

module reset
module load brics/nccl

# Serve TranslateGemma in the background on this node, and stop it when the job ends.
srun --nodes=1 --gpus=2 --cpus-per-task 72 --ntasks-per-node 1 \
    vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --config experiments/vllm_serve_config.yaml \
    --host 0.0.0.0 --port "$PORT" \
    --max-num-seqs 256 --max-model-len 8192 \
    --gpu-memory-utilization 0.92 --tensor_parallel_size=2 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null' EXIT

# Wait until the server is serving (give it ~30 min to load the 27B).
echo "Waiting for ${SERVED_NAME} to come up..."
for _ in $(seq 1 180); do
    if curl -sf "${API_BASE}/models" | grep -q "$SERVED_NAME"; then
        echo "Server is up."
        break
    fi
    sleep 10
done

# Drive every language at once; the server batches across them, so the GPUs stay saturated.
client_pids=()
for i in "${!CODES[@]}"; do
    python -m scripts.synthesize_with_translate_baseline \
        --model "openai/${SERVED_NAME}" \
        --api_base "$API_BASE" \
        --target_language "${CODES[$i]}" \
        --seed_dataset "$DATA" \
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
