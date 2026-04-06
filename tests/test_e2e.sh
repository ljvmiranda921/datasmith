#!/bin/bash
set -euo pipefail

# E2E test for the SMITE pipeline
# Requires: llama-server running on port 8080 with a GGUF model
#
# Setup:
#   brew install llama.cpp
#   huggingface-cli download google/gemma-3-1b-it-GGUF --include "gemma-3-1b-it-q4_k_m.gguf" --local-dir models/
#   llama-server --model models/gemma-3-1b-it-q4_k_m.gguf --port 8080 --n-gpu-layers 99
#
# Then run:
#   bash tests/e2e_test.sh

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
    echo "Start it with: llama-server --model models/gemma-3-1b-it-q4_k_m.gguf --port 8080"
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
echo -n "Running SMITE pipeline... "
rm -f "$OUTPUT"
uv run python -m smite.generate \
    --model "$MODEL" \
    --language "Tagalog" \
    --prompt_dataset "$SEEDS" \
    --prompt_column "prompt" \
    --max_turns 3 \
    --batch-size 3 \
    --max-concurrency 2 \
    --output_path "$OUTPUT" \
    2>/dev/null
echo "OK: pipeline completed"

# Step 4: Verify output file exists and has content
echo -n "Checking output file exists... "
if [ -f "$OUTPUT" ]; then
    echo "OK: $OUTPUT exists"
else
    echo "FAIL: $OUTPUT not found"
    exit 1
fi

# Step 5: Verify correct number of conversations
echo -n "Checking conversation count... "
LINE_COUNT=$(wc -l < "$OUTPUT" | tr -d ' ')
if [ "$LINE_COUNT" -eq 3 ]; then
    echo "OK: $LINE_COUNT conversations generated"
else
    echo "FAIL: expected 3 conversations, got $LINE_COUNT"
    exit 1
fi

# Step 6: Validate JSON structure
echo -n "Validating JSON structure... "
VALID=true
while IFS= read -r line; do
    if ! echo "$line" | python -c "
import sys, json
r = json.load(sys.stdin)
assert 'id' in r, 'missing id'
assert 'messages' in r, 'missing messages'
assert 'agent_trace' in r, 'missing agent_trace'
assert 'seed_prompt' in r, 'missing seed_prompt'
assert 'language' in r, 'missing language'
assert 'model' in r, 'missing model'
" 2>/dev/null; then
        VALID=false
        break
    fi
done < "$OUTPUT"
if $VALID; then
    echo "OK: all records have required fields"
else
    echo "FAIL: invalid JSON structure"
    exit 1
fi

# Step 7: Check messages and agent_trace are aligned
echo -n "Checking messages/agent_trace alignment... "
ALIGNED=true
while IFS= read -r line; do
    if ! echo "$line" | python -c "
import sys, json
r = json.load(sys.stdin)
assert len(r['messages']) == len(r['agent_trace']), f'mismatch: {len(r[\"messages\"])} messages vs {len(r[\"agent_trace\"])} trace entries'
for m, t in zip(r['messages'], r['agent_trace']):
    assert m['role'] == t['role'], f'role mismatch: {m[\"role\"]} vs {t[\"role\"]}'
" 2>/dev/null; then
        ALIGNED=false
        break
    fi
done < "$OUTPUT"
if $ALIGNED; then
    echo "OK: messages and agent_trace are aligned"
else
    echo "FAIL: messages and agent_trace are misaligned"
    exit 1
fi

# Step 8: Check conversation has alternating roles
echo -n "Checking alternating user/assistant roles... "
ALTERNATING=true
while IFS= read -r line; do
    if ! echo "$line" | python -c "
import sys, json
r = json.load(sys.stdin)
msgs = r['messages']
assert msgs[0]['role'] == 'user', 'first message should be user'
assert msgs[-1]['role'] == 'assistant', 'last message should be assistant'
for i in range(len(msgs) - 1):
    assert msgs[i]['role'] != msgs[i+1]['role'], f'consecutive same role at {i}'
" 2>/dev/null; then
        ALTERNATING=false
        break
    fi
done < "$OUTPUT"
if $ALTERNATING; then
    echo "OK: roles alternate correctly"
else
    echo "FAIL: roles don't alternate"
    exit 1
fi

# Summary
echo ""
echo "=== All checks passed ==="
python -c "
import json
for line in open('$OUTPUT'):
    r = json.loads(line)
    print(f'  id={r[\"id\"]} seed=\"{r[\"seed_prompt\"][:40]}\" turns={len(r[\"messages\"])}')
"
