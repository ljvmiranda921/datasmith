#!/bin/bash

set -euo pipefail

MODEL="${1:-openai/Kimi-K2.5}"

if [[ ! -f .env ]]; then
    echo "Error: .env not found in $(pwd)" >&2
    exit 1
fi

AZURE_KEY=$(set -a; source .env; echo "$OPENAI_API_KEY")
AZURE_BASE=$(set -a; source .env; echo "$OPENAI_API_BASE")

mkdir -p endpoints
cat > endpoints/multilingual-lm.env <<EOF
export SMITH_MULTILINGUAL_API_BASE=${AZURE_BASE}
export SMITH_MULTILINGUAL_MODEL=${MODEL}
export OPENAI_API_KEY=${AZURE_KEY}
EOF

echo "Wrote endpoints/multilingual-lm.env (multilingual LM -> Azure ${MODEL})"
