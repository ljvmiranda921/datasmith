#!/bin/bash
# Submit a launch/serve sbatch script and wait until the server is up.
# Tails the job's StdOut log until the SERVING line appears, prints the
# endpoint env vars, then exits (the job keeps running).
#
# Usage:
#   bash experiments/jobs/submit_and_wait.sh experiments/launch/isambard_translate_lm.sh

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
