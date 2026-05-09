#!/bin/bash
# Drop-in replacement for experiments/launch/isambard_multilingual_lm.sh:
# instead of starting a local vLLM job, point the multilingual LM at an
# Azure-hosted model (e.g., Kimi-K2.5).
#
# Writes endpoints/multilingual-lm.env in the same shape as the launch
# script would have. After running this, just `source` that file like any
# other endpoint.
#
# Usage:
#   bash experiments/launch/isambard_azure.sh
#   source endpoints/multilingual-lm.env
#
# Reads OPENAI_API_BASE and OPENAI_API_KEY from .env (the Azure values).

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
