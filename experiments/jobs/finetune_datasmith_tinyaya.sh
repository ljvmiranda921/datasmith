module load brics/nccl

LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"

declare -A ISO3=(
    [Arabic]=ara [German]=deu [French]=fra [Spanish]=spa [Japanese]=jpn
    [Czech]=ces [Indonesian]=ind [Tagalog]=tgl [Cebuano]=ceb [Swahili]=swa [Yoruba]=yor
)
RUN_NAME="ours-${ISO3[$LANGUAGE]}"

# tiny-aya is cohere2 with a Cohere/Aya template unsloth has no preset for, so we keep the
# model's native template and mask on its Cohere turn markers.
BASE_MODEL="CohereLabs/tiny-aya-global"
CHAT_TEMPLATE="native"
INSTRUCTION_PART="<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
RESPONSE_PART="<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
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

torchrun \
    --standalone \
    --nproc_per_node="$NPROC" \
    scripts/finetune.py \
    --input_dataset "$DATA" \
    --base_model "$BASE_MODEL" \
    --run_name "$RUN_NAME" \
    --chat_template "$CHAT_TEMPLATE" \
    --instruction_part "$INSTRUCTION_PART" \
    --response_part "$RESPONSE_PART" \
    --output_model_name "$OUTPUT_MODEL" \
    --num_epochs "$NUM_EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --max_train_samples 5000 \
    --use_lora \
    --save_mode merged_16bit
