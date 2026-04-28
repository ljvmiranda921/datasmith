#!/bin/bash
set -euo pipefail

# E2E test for the SMITH pipeline

# Ensure we run from the project root
cd "$(dirname "$0")/.."

MODEL="openai/functiongemma-270m-it"
LLAMA_URL="http://localhost:8080/v1"
OUTPUT="data/test_output.jsonl"
SEEDS="data/test_seeds.jsonl"

export OPENAI_API_BASE="$LLAMA_URL"
export OPENAI_API_KEY="dummy"

cleanup() {
    rm -f "$OUTPUT" "$SEEDS"
}
trap cleanup EXIT

echo "=== SMITH E2E Test ==="
echo ""

# Step 1: Check llama.cpp server is running
echo -n "Checking llama.cpp server... "
if curl -s "$LLAMA_URL/models" > /dev/null 2>&1; then
    echo "OK: llama.cpp server is running"
else
    echo "FAIL: llama.cpp server not reachable at $LLAMA_URL"
    echo "Start it with: llama-server --model models/functiongemma-270m-it-Q4_K_M.gguf --port 8080 --jinja --ctx-size 8192"
    exit 1
fi

# Step 2: Create test seed prompts
echo -n "Creating test seed prompts... "
mkdir -p data
cat > "$SEEDS" << 'EOF'
{"prompt": "Philippine mythology"}
{"prompt": "How to cook adobo"}
{"prompt": "The history of Manila"}
EOF
echo "OK: wrote 3 seed prompts to $SEEDS"

# Step 3: Run the pipeline
echo "Running SMITH pipeline..."
rm -f "$OUTPUT"
uv run python -m smith.generate_per_turn \
    --model "$MODEL" \
    --language "Tagalog" \
    --prompt_dataset "$SEEDS" \
    --prompt_column "prompt" \
    --max_turns 3 \
    --batch-size 3 \
    --max-concurrency 2 \
    --output_path "$OUTPUT"
echo "OK: pipeline completed"

# Step 4: Print conversations
echo ""
echo "=== Generated Conversations ==="
python -c "
import json
for line in open('$OUTPUT'):
    r = json.loads(line)
    print(f'\n--- Conversation {r[\"id\"]} (seed: {r[\"seed_prompt\"]}) ---')
    for m in r['messages']:
        print(f'  [{m[\"role\"]}]: {m[\"content\"][:200]}')
"

# Step 5: Verify output
echo ""
echo "Validating output..."
uv run pytest tests/test_e2e_output.py -v
