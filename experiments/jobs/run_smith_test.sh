# Here's our dev-loop setup

# DATA="ljvmiranda921/tulu-3-sft-subsampled-english-only"
DATA="ljvmiranda921/gsd-seed-english"
LIMIT=3
OUTPUT="outputs/test_output.jsonl"

# export OPENAI_API_BASE="$LLAMA_URL"
# export OPENAI_API_BASE="https://ljvm2-edge-llm-resource.services.ai.azure.com/api/projects/ljvm2-edge-llm/openai/v1/responses"
# MODEL="openai/gpt-5.4-mini"  # no agent trace
MODEL="openai/Kimi-K2.5"  # best so far and can reason...
# MODEL="openai/Mistral-Large-3"  # i dunno takes some time. maybe try generate full trajectory? still too long
# LLAMA_URL="http://localhost:8080/v1"

# python -m smith.generate_per_turn \
python -m smith.generate_full_trajectory \
    --model "$MODEL" \
    --language "Tagalog" \
    --prompt_dataset "$DATA" \
    --prompt_column "prompt" \
    --max_turns 8 \
    --batch_size 1 \
    --shuffle \
    --limit "$LIMIT" \
    --max_concurrency 1 \
    --output_path "$OUTPUT"
