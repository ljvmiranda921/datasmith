module load brics/nccl

# Smoke test: does unsloth FastLanguageModel load + LoRA-finetune CohereLabs/tiny-aya-global?
# tiny-aya is cohere2 arch with a Cohere/Aya chat template that unsloth has no preset for,
# so we keep the model's native template (--chat_template native) and use Cohere turn markers.
LANGUAGES=("Arabic" "German" "French" "Spanish" "Japanese" "Czech" "Indonesian" "Tagalog" "Cebuano" "Swahili" "Yoruba")
LANGUAGE="${LANGUAGES[${SLURM_ARRAY_TASK_ID:-0}]}"   # default = one language (Arabic); pick others via SLURM_ARRAY_TASK_ID / --array

declare -A ISO3=(
    [Arabic]=ara [German]=deu [French]=fra [Spanish]=spa [Japanese]=jpn
    [Czech]=ces [Indonesian]=ind [Tagalog]=tgl [Cebuano]=ceb [Swahili]=swa [Yoruba]=yor
)
RUN_NAME="test-tinyaya-${ISO3[$LANGUAGE]}"

BASE_MODEL="CohereLabs/tiny-aya-global"
CHAT_TEMPLATE="native"
INSTRUCTION_PART="<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
RESPONSE_PART="<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
DATA="ljvmiranda921/gsd-smith-${LANGUAGE}"
OUTPUT_MODEL="ljvmiranda921/gsd-sft-dev"
NUM_EPOCHS=1
LEARNING_RATE=2e-4
MAX_SEQ_LENGTH=2048
NPROC=${SLURM_GPUS:-1}   # GPUs per node -> DDP world size

echo "smoke test -> $BASE_MODEL ($LANGUAGE) | template=$CHAT_TEMPLATE | SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "torch.cuda.device_count() = $(python -c 'import torch; print(torch.cuda.device_count())')"
GPU_LOG="logs/gpu-usage-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.csv"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv -l 30 > "$GPU_LOG" &
trap 'kill $! 2>/dev/null || true' EXIT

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
    --max_train_samples 100 \
    --eval_split_size 0 \
    --use_lora \
    --save_mode lora
