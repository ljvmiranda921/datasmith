# Continuous LoRA finetune of gemma-3-12b-it on each DataSmith language, one
# array task per language, using DDP across 2 GPUs.
#
# Usage (override the wrapper's --gpus=1 to get 2 GPUs for DDP):
#   sbatch --array=0-11 --gpus=2 experiments/slurm_submit.isambard experiments/jobs/finetune_datasmith.sh
#
# Single language (e.g. Tagalog is index 7):
#   sbatch --array=7 --gpus=2 experiments/slurm_submit.isambard experiments/jobs/finetune_datasmith.sh

# torchrun/DDP needs NCCL (the wrapper only loads cray-python).
module load brics/nccl

# finetune.py needs HF_TOKEN and WANDB_API_KEY; pull from .env if not exported.
if [[ -f .env ]]; then
    [[ -z "${HF_TOKEN:-}" ]]      && export HF_TOKEN=$(grep -E '^HF_TOKEN=' .env      | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
    [[ -z "${WANDB_API_KEY:-}" ]] && export WANDB_API_KEY=$(grep -E '^WANDB_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
fi

LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"

# ISO 639-3 codes for the run name (revision = ours-<code>).
declare -A ISO3=(
    [Arabic]=ara [German]=deu [French]=fra [Spanish]=spa [Japanese]=jpn
    [Czech]=ces [Indonesian]=ind [Tagalog]=tgl [Cebuano]=ceb [Swahili]=swa [Yoruba]=yor
)
RUN_NAME="ours-${ISO3[$LANGUAGE]}"

BASE_MODEL="google/gemma-3-12b-it"
CHAT_TEMPLATE="gemma-3"
DATA="ljvmiranda921/gsd-smith-${LANGUAGE}"
OUTPUT_MODEL="ljvmiranda921/gsd-sft-dev"
NUM_EPOCHS=2
LEARNING_RATE=2e-4
MAX_SEQ_LENGTH=2048
NPROC=${SLURM_GPUS:-2}   # GPUs per node -> DDP world size

echo "task ${SLURM_ARRAY_TASK_ID:-0} -> ${LANGUAGE} | SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "torch.cuda.device_count() = $(python -c 'import torch; print(torch.cuda.device_count())')"
GPU_LOG="logs/gpu-usage-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv -l 30 > "$GPU_LOG" &
trap 'kill $! 2>/dev/null || true' EXIT
echo "Live per-GPU utilisation -> ${GPU_LOG}"

# torchrun -> Unsloth auto-enables DDP for >1 GPU.
torchrun \
    --standalone \
    --nproc_per_node="$NPROC" \
    scripts/finetune.py \
    --input_dataset "$DATA" \
    --base_model "$BASE_MODEL" \
    --run_name "$RUN_NAME" \
    --chat_template "$CHAT_TEMPLATE" \
    --output_model_name "$OUTPUT_MODEL" \
    --num_epochs "$NUM_EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --max_train_samples 5000 \
    --use_lora \
    --save_mode merged_16bit
