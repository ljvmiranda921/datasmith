source endpoints/main-lm.env

MODEL="${MAIN_LM_MODEL:-openai/qwen3-32b}"
MAX_TURNS=8
TEMPERATURE=1.0
BATCH_SIZE=32
MAX_CONCURRENCY=8
LIMIT=1000

LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba" "Kikuyu")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"

DATA="ljvmiranda921/gsd-seed-english"
OUTPUT="outputs/baseline-teacher-${LANGUAGE}.jsonl"
OUTPUT_HF_DATASET="ljvmiranda921/gsd-teacher-${LANGUAGE}"

python -m scripts.synthesize_with_teacher \
    --model "$MODEL" \
    --api_base "$OPENAI_API_BASE" \
    --language "$LANGUAGE" \
    --seed_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns "$MAX_TURNS" \
    --temperature "$TEMPERATURE" \
    --batch_size "$BATCH_SIZE" \
    --shuffle \
    --limit "$LIMIT" \
    --max_concurrency "$MAX_CONCURRENCY" \
    --output_path "$OUTPUT" \
    --push_to_hub "$OUTPUT_HF_DATASET" \
    --append
