#!/usr/bin/env bash
# Usage:
#   bash experiments/jobs/local_run_teacher.sh [LANGUAGE ...]
#   bash experiments/jobs/local_run_teacher.sh Tagalog
#   bash experiments/jobs/local_run_teacher.sh Tagalog Swahili Cebuano

set -uo pipefail

MODEL="${MODEL:-openai/Kimi-K2.5}"
MAX_TURNS="${MAX_TURNS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
LIMIT="${LIMIT:-1000}"
DATA="${DATA:-ljvmiranda921/gsd-seed-english}"

LANGUAGES=("$@")
if [ ${#LANGUAGES[@]} -eq 0 ]; then
    LANGUAGES=("Tagalog")
fi

for LANGUAGE in "${LANGUAGES[@]}"; do
    echo "=== Teacher baseline (local): ${LANGUAGE} ==="
    OUTPUT="outputs/baseline-teacher-${LANGUAGE}.jsonl"
    OUTPUT_HF_DATASET="ljvmiranda921/gsd-teacher-${LANGUAGE}"

    .venv/bin/python -m scripts.synthesize_with_teacher \
        --model "$MODEL" \
        --language "$LANGUAGE" \
        --seed_dataset "$DATA" \
        --prompt_column "prompt" \
        --max_turns "$MAX_TURNS" \
        --temperature "$TEMPERATURE" \
        --batch_size "$BATCH_SIZE" \
        --max_concurrency "$MAX_CONCURRENCY" \
        --limit "$LIMIT" \
        --shuffle \
        --output_path "$OUTPUT" \
        --push_to_hub "$OUTPUT_HF_DATASET" \
        --append
done
