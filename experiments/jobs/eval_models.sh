source .venv-eval/bin/activate          
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
python -m scripts.evaluate_model "$@" --push_to_hub ljvmiranda921/gsd-sft-evals
