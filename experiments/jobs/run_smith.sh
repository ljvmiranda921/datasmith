# Submit as a SLURM array to fan out across languages, e.g.:
#   sbatch --array=0-11 experiments/slurm_submit.ltl experiments/jobs/run_smith.sh
# Each task picks one entry from LANGUAGES via $SLURM_ARRAY_TASK_ID.

MODEL="openai/Kimi-K2.5"
MAX_TURNS=8
BATCH_SIZE=1
MAX_CONCURRENCY=1
LIMIT=1000
OUTPUT_HF_DATASET="ljvmiranda921/gsd-smith-all"

LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba" "Kikuyu")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"

DATA="ljvmiranda921/gsd-seed-english"
OUTPUT="outputs/smith-${LANGUAGE}.jsonl"

python -m smith.generate_full_trajectory \
    --model "$MODEL" \
    --language "$LANGUAGE" \
    --prompt_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns "$MAX_TURNS" \
    --batch_size "$BATCH_SIZE" \
    --shuffle \
    --limit "$LIMIT" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --output_path "$OUTPUT" \
    --push_to_hub "$OUTPUT_HF_DATASET" \
    --push_to_hub_config "$LANGUAGE"
