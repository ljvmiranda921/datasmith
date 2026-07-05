#!/bin/bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$here/../../.."

cp "$root/annotation/theme.py" "$here/theme.py"
sed 's/from annotation.theme import/from theme import/' "$root/annotation/gradio_human_evaluation.py" > "$here/gradio_human_evaluation.py"
echo "Vendored gradio_human_evaluation.py and theme.py into $here"
