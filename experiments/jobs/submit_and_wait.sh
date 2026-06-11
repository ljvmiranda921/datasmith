#!/bin/bash

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <sbatch-script> [extra args...]"
    exit 1
fi

JOBID=$(sbatch --parsable "$@")
echo "Submitted job ${JOBID}"

LOG=""
while [[ -z "$LOG" || ! -f "$LOG" ]]; do
    LOG=$(scontrol show job "$JOBID" 2>/dev/null | sed -n 's/.*StdOut=\([^ ]*\).*/\1/p')
    sleep 2
done
echo "Tailing ${LOG}"

until grep -q "^SERVING " "$LOG" 2>/dev/null; do sleep 2; done

grep -E "^(SERVING |OPENAI_API_BASE=|SMITH_.*=)" "$LOG"
echo
echo "source endpoints/<served-name>.env to load env vars."
