# Here's our dev-loop setup

MODEL="openai/generatormodel"
LLAMA_URL="http://localhost:8080/v1"
# DATA="ljvmiranda921/tulu-3-sft-subsampled-english-only"
DATA="ljvmiranda921/gsd-seed-english"
LIMIT=30
OUTPUT="data/test_output.jsonl"

export OPENAI_API_BASE="$LLAMA_URL"
export OPENAI_API_KEY="dummy"

python -m smith.generate \
    --model "$MODEL" \
    --language "English" \
    --prompt_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns 3 \
    --batch-size 3 \
    --shuffle \
    --limit "$LIMIT" \
    --max-concurrency 8 \
    --output_path "$OUTPUT"