# Here's our dev-loop setup

MODEL="local/generator-model"
LLAMA_URL="http://localhost:8080/v1"
# DATA="ljvmiranda921/tulu-3-sft-subsampled-english-only"
DATA="ljvmiranda921/gsd-seed-english"
LIMIT=3
OUTPUT="outputs/test_output.jsonl"

export OPENAI_API_BASE="$LLAMA_URL"
export OPENAI_API_KEY="dummy"

# python -m smith.generate_per_turn \
python -m smith.generate_full_trajectory \
    --model "$MODEL" \
    --language "English" \
    --prompt_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns 8 \
    --batch-size 1 \
    --shuffle \
    --limit "$LIMIT" \
    --max-concurrency 1 \
    --output_path "$OUTPUT"