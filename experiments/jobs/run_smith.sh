# Usage:
#   sbatch --array=0-11 experiments/slurm_submit.ltl experiments/jobs/run_smith.sh

source endpoints/main-lm.env
source endpoints/translategemma.env
source endpoints/multilingual-lm.env

MODEL="${MAIN_LM_MODEL:-openai/qwen3-32b}"
MAX_TURNS=8
BATCH_SIZE=16
MAX_CONCURRENCY=3
LIMIT=1000

LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba" "Kikuyu")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"

DATA="ljvmiranda921/gsd-seed-english"
OUTPUT="outputs/smith-${LANGUAGE}.jsonl"
OUTPUT_HF_DATASET="ljvmiranda921/gsd-smith-${LANGUAGE}"

python -m smith.generate_full_trajectory \
    --model "$MODEL" \
    --language "$LANGUAGE" \
    --prompt_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns "$MAX_TURNS" \
    --batch_size "$BATCH_SIZE" \
    --shuffle \
    --limit "$LIMIT" \
    --max_concurrency "$MAX_CONCURRENCY" \
    --min_tool_calls 5 \
    --output_path "$OUTPUT" \
    --push_to_hub "$OUTPUT_HF_DATASET" \
    --append
