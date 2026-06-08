source endpoints/translategemma.env

MODEL="${SMITH_TRANSLATION_MODEL:-openai/translategemma}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
LIMIT="${LIMIT:-1000}"

CODES=("ar"     "de"     "fr"     "es"      "ja"       "cs"    "id"          "tl"      "ceb"     "sw"      "yo"     "ki")
NAMES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba" "Kikuyu")
IDX="${SLURM_ARRAY_TASK_ID:-0}"
CODE="${CODES[$IDX]}"
NAME="${NAMES[$IDX]}"

DATA="ljvmiranda921/gsd-seed-english"
OUTPUT="outputs/baseline-translate-${NAME}.jsonl"
OUTPUT_HF_DATASET="ljvmiranda921/gsd-translate-${NAME}"

python -m scripts.synthesize_with_translate_baseline \
    --model "$MODEL" \
    --api_base "$SMITH_TRANSLATION_API_BASE" \
    --target_language "$CODE" \
    --seed_dataset "$DATA" \
    --message_column "message" \
    --batch_size "$BATCH_SIZE" \
    --shuffle \
    --limit "$LIMIT" \
    --max_concurrency "$MAX_CONCURRENCY" \
    --output_path "$OUTPUT" \
    --push_to_hub "$OUTPUT_HF_DATASET" \
    --append
