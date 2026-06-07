#!/usr/bin/env bash
# Teacher baseline, run LOCALLY (no Slurm). Azure creds come from .env, so don't pass --api_base.
#
# Usage:     bash experiments/jobs/local_run_teacher.sh [LANGUAGE ...]
# Detached:  nohup caffeinate -is bash experiments/jobs/local_run_teacher.sh Tagalog >/dev/null 2>&1 &
# Cancel:    kill -- -<PGID>   (PGID is the number in the log name: logs/teacher-<PGID>.log)

set -uo pipefail

mkdir -p logs
PGID=$(ps -o pgid= -p $$ | tr -d ' ')
LOG="logs/teacher-${PGID}.log"
exec >> "$LOG" 2>&1
echo "pgid=$PGID  —  stop everything with:  kill -- -$PGID"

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
