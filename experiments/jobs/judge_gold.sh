#!/bin/bash
#SBATCH --job-name=judge-gold
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=2:00:00
#SBATCH --output=logs_vllm/%x.%j.out

MODEL="${MODEL:-openai/gpt-oss-120b}"
PORT="${PORT:-8081}"
SERVED_NAME="judge"
API_BASE="http://localhost:${PORT}/v1"

INPUT_DATASET="${INPUT_DATASET:-ljvmiranda921/gsd-gold-traj}"
OUTPUT_PATH="${OUTPUT_PATH:-data/judge_on_gold.jsonl}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"

source .venv/bin/activate
export HF_HOME=$PROJECTDIR/ljvm2/huggingface
export HF_HUB_CACHE=$PROJECTDIR/ljvm2/hf_hub
export VLLM_CACHE_ROOT=$PROJECTDIR/ljvm2/vllm
export TMPDIR=$PROJECTDIR/ljvm2/tmp
export TIKTOKEN_RS_CACHE_DIR="$PWD/experiments/assets/tiktoken"
mkdir -p logs outputs data "$TMPDIR"
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

module reset
module load brics/nccl

srun --nodes=1 --gpus=1 --cpus-per-task 72 --ntasks-per-node 1 \
    vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --config experiments/vllm_serve_config.yaml \
    --host 0.0.0.0 --port "$PORT" \
    --max-num-seqs 64 --max-model-len 32768 \
    --gpu-memory-utilization 0.92 --tensor_parallel_size=1 &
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
    --max_concurrency "$MAX_CONCURRENCY" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --reasoning_effort "$REASONING_EFFORT" \
    2>&1 | tee "logs/judge-gold.log"

echo "Judge-on-gold done."
