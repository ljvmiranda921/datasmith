#!/bin/bash
set -euo pipefail

# E2E test for the SMITE pipeline
# Requires: llama-server running on port 8080 with a GGUF model
#
# Setup:
#   brew install llama.cpp
#   huggingface-cli download unsloth/gemma-3-1b-it-GGUF --include "gemma-3-1b-it-Q4_K_M.gguf" --local-dir models/
#   llama-server --model models/gemma-3-1b-it-q4_k_m.gguf --port 8080 --jinja --ctx-size 4096 --n-gpu-layers 99
#
# Then run:
#   bash tests/test_e2e.sh

# Ensure we run from the project root
cd "$(dirname "$0")/.."

MODEL="openai/gemma-3-1b-it"
LLAMA_URL="http://localhost:8080/v1"
OUTPUT="data/test_output.jsonl"
SEEDS="data/test_seeds.jsonl"

export OPENAI_API_BASE="$LLAMA_URL"
export OPENAI_API_KEY="dummy"

cleanup() {
    rm -f "$OUTPUT" "$SEEDS"
}
trap cleanup EXIT

echo "=== SMITE E2E Test ==="
echo ""

# Step 1: Check llama.cpp server is running
echo -n "Checking llama.cpp server... "
if curl -s "$LLAMA_URL/models" > /dev/null 2>&1; then
    echo "OK: llama.cpp server is running"
else
    echo "FAIL: llama.cpp server not reachable at $LLAMA_URL"
    echo "Start it with: llama-server --model models/gemma-3-1b-it-q4_k_m.gguf --port 8080 --jinja --ctx-size 8192"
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
echo "Running SMITE pipeline..."
rm -f "$OUTPUT"
uv run python -m smite.generate \
    --model "$MODEL" \
    --language "Tagalog" \
    --prompt_dataset "$SEEDS" \
    --prompt_column "prompt" \
    --max_turns 3 \
    --batch-size 3 \
    --max-concurrency 2 \
    --output_path "$OUTPUT"
echo "OK: pipeline completed"

# Step 4: Verify output
echo ""
echo "Validating output..."
uv run pytest tests/test_e2e_output.py -v
