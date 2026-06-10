source .venv-eval/bin/activate          # override the wrapper's .venv (lm-eval + vLLM live here)
if [[ -f .env && -z "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN=$(grep -E '^HF_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
fi
python -m scripts.evaluate_model --revision_substring "$1" --push_to_hub ljvmiranda921/gsd-sft-evals
