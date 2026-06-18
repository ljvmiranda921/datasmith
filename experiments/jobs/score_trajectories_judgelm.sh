#!/bin/bash
#SBATCH --job-name=score-judgelm
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --time=8:00:00
#SBATCH --output=logs_vllm/%x.%j.out

set -uo pipefail

# Judge model served locally via vLLM, then scored against on the same node.
MODEL="${MODEL:-Qwen/Qwen2.5-32B-Instruct}"   # override with MODEL=... ; must fit tensor_parallel_size=2
PORT="${PORT:-8081}"
SERVED_NAME="judge"
API_BASE="http://localhost:${PORT}/v1"

INPUT_DATASET="${INPUT_DATASET:-ljvmiranda921/gsd-trajectories}"   # repo holding agent_trace (+ messages)
OUTPUT_PATH="${OUTPUT_PATH:-outputs/trajectory_scores.jsonl}"
PUSH_TO_HUB="${PUSH_TO_HUB:-ljvmiranda921/gsd-trajectory-scores}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
TEMPERATURE="${TEMPERATURE:-0.0}"
LIMIT="${LIMIT:-}"

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface
export HF_HUB_CACHE=$PROJECTDIR/ljvm2/hf_hub
export VLLM_CACHE_ROOT=$PROJECTDIR/ljvm2/vllm
export TMPDIR=$PROJECTDIR/ljvm2/tmp
mkdir -p logs outputs "$TMPDIR"
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
# litellm's openai provider needs a key set even for a local vLLM server (any value works).
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

module reset
module load brics/nccl

srun --nodes=1 --gpus=2 --cpus-per-task 72 --ntasks-per-node 1 \
    vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --config experiments/vllm_serve_config.yaml \
    --host 0.0.0.0 --port "$PORT" \
    --max-num-seqs 256 --max-model-len 32768 \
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

python -m scripts.score_trajectories_judgelm \
    --model "openai/${SERVED_NAME}" \
    --api_base "$API_BASE" \
    --input_dataset "$INPUT_DATASET" \
    --output_path "$OUTPUT_PATH" \
    --reference_trajectories scripts/reference_trajectories.jsonl \
    --batch_size "$BATCH_SIZE" \
    --max_concurrency "$MAX_CONCURRENCY" \
    --temperature "$TEMPERATURE" \
    ${LIMIT:+--limit "$LIMIT"} \
    --push_to_hub "$PUSH_TO_HUB" \
    --append \
    2>&1 | tee "logs/score-judgelm.log"

echo "Scoring done."
