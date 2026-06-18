"""Finetune a model on a dataset using Unsloth."""

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

# Unsloth must be imported before torch and trl so that it can patch them properly.
from unsloth import FastLanguageModel  # isort: skip
from unsloth import is_bfloat16_supported  # isort: skip
from unsloth.chat_templates import (
    CHAT_TEMPLATES,
    get_chat_template,
    train_on_responses_only,
)  # isort: skip
from unsloth.models.loader_utils import prepare_device_map  # isort: skip
import torch
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO,
)


def get_args():
    # fmt: off
    description = "Finetune a model on a dataset using Unsloth."
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input_dataset", type=str, required=True, help="HuggingFace dataset to use for finetuning. Must contain a 'messages' field in the OpenAI format.")
    parser.add_argument("--base_model", type=str, default="google/gemma-3-12b-it", help="Base model to use for finetuning.")
    parser.add_argument("--run_name", type=str, required=True, help="Name of the run. This will be used to identify the model in W&B and also as a revision to the HuggingFace model in --output_model_name. Will be added as a suffix to a timestamp.")
    parser.add_argument("--chat_template", type=str, choices=list(CHAT_TEMPLATES.keys()) + ["native"], default="gemma-3", help="Chat template to use for formatting the messages. Pass 'native' to keep the model tokenizer's own template (for models unsloth has no template for, e.g. Cohere/Aya).")
    parser.add_argument("--instruction_part", type=lambda s: s.encode().decode("unicode_escape"), default="<start_of_turn>user\n", help="Turn marker that begins a user message. Must match the chat template. Defaults to gemma-3. Pass '\\n' for newlines.")
    parser.add_argument("--response_part", type=lambda s: s.encode().decode("unicode_escape"), default="<start_of_turn>model\n", help="Turn marker that begins an assistant message; everything before it is masked from the loss. Must match the chat template.")
    parser.add_argument("--output_model_name", type=str, default="ljvmiranda921/gsd-sft-dev", help="Name of the output model (HuggingFace ID) to save after finetuning.")
    parser.add_argument("--num_epochs", type=int, default=2, help="Number of epochs to finetune for.")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate for finetuning.")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length for the model.")
    parser.add_argument("--use_lora", action="store_true", help="If set, will use LoRA for finetuning.")
    parser.add_argument("--load_in_4bit", action="store_true", help="If set, will load the model in 4-bit precision to save memory.")
    parser.add_argument("--save_mode", choices=["merged_16bit", "merged_4bit", "lora", "full"], default="merged_16bit", help="Precision for saving the finetuned model.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="If set, will limit the number of training samples to this number when sampling.")
    parser.add_argument("--eval_split_size", type=float, default=0.05, help="Fraction of the dataset to hold out for evaluation. Set to 0 to disable evaluation.")
    parser.add_argument("--input_dataset_filter", type=str, default=None, help="JSON string representing a filter to apply to the input dataset before finetuning. The keys should be the field names and the values should be the values to filter by. This is an AND operation.")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed for reproducibility.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token:
        raise ValueError("Please set the HF_TOKEN env variable!")
    if not os.getenv("WANDB_API_KEY", ""):
        raise ValueError("Please set the WANDB_API_KEY env variable!")
    os.environ["WANDB_PROJECT"] = "multilingual-synthetic-data"

    # Set-up the run name
    run_name = f"{datetime.now().strftime('%y%m%dT%H%M%S')}-gsd-{args.base_model.replace('/', '_')}"
    if args.use_lora:
        run_name += "-lora"
    if args.load_in_4bit:
        run_name += "-4bit"
    if args.run_name:
        # Append custom run name suffix
        run_name += f"-{args.run_name}"
    logging.info(f"Starting finetuning run: {run_name}")

    device_map, distributed = prepare_device_map()
    model, tokenizer = get_model_and_tokenizer(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        use_lora=args.use_lora,
        token=hf_token,
        device_map=device_map,
    )

    dataset = prepare_training_data(
        dataset_name=args.input_dataset,
        tokenizer=tokenizer,
        chat_template=args.chat_template,
        input_dataset_filter=args.input_dataset_filter,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
        show_samples=True,
    )

    # Hold out a fraction for evaluation so we can watch the eval loss curve.
    eval_dataset = None
    if args.eval_split_size and args.eval_split_size > 0:
        split = dataset.train_test_split(test_size=args.eval_split_size, seed=args.seed)
        dataset, eval_dataset = split["train"], split["test"]
        logging.info(
            f"Holding out {len(eval_dataset)} eval samples ({args.eval_split_size:.0%}); "
            f"training on {len(dataset)}."
        )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,  # Can make training 5x faster for short sequences.
        args=SFTConfig(
            # Batching & throughput
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            dataset_num_proc=2,
            group_by_length=True,
            # Optimization schedule
            num_train_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            warmup_ratio=0.03,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            weight_decay=0.001,
            # Precision
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            # Distributed (DDP)
            ddp_find_unused_parameters=True if distributed else None,
            # Logging
            logging_steps=10,
            # Evaluation
            per_device_eval_batch_size=2,
            eval_strategy="steps" if eval_dataset is not None else "no",
            eval_steps=50,
            # Checkpointing & best-model selection
            save_strategy="steps" if eval_dataset is not None else "no",
            save_steps=50,
            save_total_limit=2,
            load_best_model_at_end=eval_dataset is not None,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            # Reproducibility, output & reporting
            seed=args.seed,
            output_dir=f"outputs/{run_name}",
            report_to="wandb",
            run_name=run_name,
            hub_private_repo=False,
        ),
        # Stop once eval loss stops improving for 3 consecutive evals.
        callbacks=(
            [EarlyStoppingCallback(early_stopping_patience=3)]
            if eval_dataset is not None
            else None
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part=args.instruction_part,
        response_part=args.response_part,
    )

    # Train the model and report stats and usage
    start_gpu_memory, max_memory = show_gpu_info()
    trainer_stats = trainer.train()
    show_training_stats(start_gpu_memory, max_memory, trainer_stats)

    # Save the finetuned model (only on the main process to avoid DDP ranks
    # racing on the same Hub branch / local directory).
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        save_finetuned_model(
            run_name,
            model=model,
            tokenizer=tokenizer,
            output_hf_name=args.output_model_name,
            save_precision=args.save_mode,
            token=hf_token,
        )


def get_model_and_tokenizer(
    model_name: str,
    max_seq_length: int = 2048,
    dtype=None,
    load_in_4bit: bool = False,
    use_lora: bool = False,
    lora_r: int = 16,
    token: str = None,
    device_map=None,
):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        full_finetuning=not use_lora,
        token=token,
        device_map=device_map,
        attn_implementation="sdpa",
    )

    if use_lora:
        logging.info("Applying LoRA adapters for finetuning.")
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_r,  # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=16,
            lora_dropout=0,  # Supports any, but = 0 is optimized
            bias="none",  # Supports any, but = "none" is optimized
            use_gradient_checkpointing="unsloth",  # True or "unsloth" for very long context
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )

    model.config.use_cache = False
    return model, tokenizer


def is_valid_conversation(messages: list[dict]) -> bool:
    """True if the dialogue strictly alternates user/assistant: starts with user,
    ends with assistant, and every turn has non-empty content."""
    if not messages:
        return False
    for i, m in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected or not m["content"].strip():
            return False
    return messages[-1]["role"] == "assistant"


def prepare_training_data(
    dataset_name: str,
    tokenizer,
    chat_template: str,
    input_dataset_filter: str,
    messages_key: str = "messages",
    max_train_samples: int = None,
    seed: int = 42,
    show_samples: bool = False,
) -> Dataset:
    """Apply chat template to the post-training dataset. Expects a 'messages' field in the dataset."""

    def _formatting_prompts_func(examples):
        messages = examples[messages_key]
        texts = [
            tokenizer.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=False
            )
            for msg in messages
        ]
        return {"text": texts}

    if chat_template != "native":
        tokenizer = get_chat_template(tokenizer, chat_template=chat_template)
    dataset = load_dataset(dataset_name, split="train")

    before = len(dataset)
    dataset = dataset.filter(
        lambda example: is_valid_conversation(example[messages_key])
    )
    if len(dataset) < before:
        logging.info(f"Dropped {before - len(dataset)} malformed conversations (not strictly alternating); {len(dataset)} remain.")  # fmt: skip
    if input_dataset_filter:
        try:
            filter_dict = json.loads(input_dataset_filter)
        except json.JSONDecodeError as e:
            raise ValueError(
                "Invalid --input_dataset_filter value "
                f"{input_dataset_filter!r}. Expected a JSON object mapping field names to values."
            ) from e
        if not isinstance(filter_dict, dict):
            raise ValueError(
                "Invalid --input_dataset_filter value "
                f"{input_dataset_filter!r}. Expected a JSON object mapping field names to values."
            )
        logging.info(f"Applying filter to dataset: {filter_dict}")
        dataset = dataset.filter(
            lambda example: all(example[k] == v for k, v in filter_dict.items())
        )

    if max_train_samples is not None:
        n = min(max_train_samples, len(dataset))
        if max_train_samples > len(dataset):
            logging.info(f"Requested {max_train_samples} samples > dataset size {len(dataset)}; using all {len(dataset)}.")  # fmt: skip
        else:
            logging.info(f"Sampling {n} samples from the dataset.")
        dataset = dataset.shuffle(seed=seed).select(range(n))

    dataset = dataset.map(_formatting_prompts_func, batched=True)

    if show_samples:
        print("=" * 80)
        print("Showing first 3 instances of the dataset:")
        print("=" * 80)
        for i in range(min(3, len(dataset))):
            print(f"\n[Instance {i+1}]")
            print("Messages field:")
            print(json.dumps(dataset[i][messages_key], indent=2))
            print("-" * 80)

    return dataset


def show_gpu_info() -> tuple[float, float]:
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    logging.info(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    logging.info(f"{start_gpu_memory} GB of memory reserved.")
    return start_gpu_memory, max_memory


def show_training_stats(start_gpu_memory: float, max_memory: float, trainer_stats):
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
    # fmt: off
    logging.info(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
    logging.info(f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training.")
    logging.info(f"Peak reserved memory = {used_memory} GB.")
    logging.info(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    logging.info(f"Peak reserved memory % of max memory = {used_percentage} %.")
    logging.info(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")
    # fmt: on


def save_finetuned_model(
    run_name: str,
    *,
    model,
    tokenizer,
    output_hf_name: str,
    save_precision: str,
    token: str,
):
    commit_message = f"ckpt for {run_name}"
    if save_precision in ["merged_16bit", "merged_4bit"]:
        # TODO: push_to_hub_merged currently ignores revision for some reason
        # let's use an alternative approach
        # model.push_to_hub_merged(
        #     output_hf_name,
        #     tokenizer,
        #     revision=run_name,
        #     save_method=save_precision,
        #     token=token,
        #     private=True,
        #     commit_message=commit_message,
        # )

        # Temporary solution: save locally then upload using HfAPI
        local_save_dir = Path("models") / run_name
        local_save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(
            local_save_dir, tokenizer, save_method=save_precision
        )
        try:
            api = HfApi()
            api.create_repo(
                repo_id=output_hf_name,
                repo_type="model",
                private=True,
                exist_ok=True,
                token=token,
            )
            api.create_branch(
                repo_id=output_hf_name,
                branch=run_name,
                repo_type="model",
                exist_ok=True,
                token=token,
            )
            api.upload_folder(
                folder_path=local_save_dir,
                repo_id=output_hf_name,
                repo_type="model",
                path_in_repo=".",
                revision=run_name,
                commit_message=commit_message,
                token=token,
            )
        except Exception as e:
            logging.error(f"Upload failed, keeping local directory: {e}")
            raise
        else:
            # Delete local directory to save some space in the cluster
            shutil.rmtree(local_save_dir)
            logging.info(
                f"Successfully uploaded and deleted local directory: {local_save_dir}"
            )

    elif save_precision in ["lora", "full"]:
        # push_to_hub(revision=...) requires the branch to already exist, so
        # ensure the repo and branch are there first.
        api = HfApi()
        api.create_repo(
            repo_id=output_hf_name,
            repo_type="model",
            private=True,
            exist_ok=True,
            token=token,
        )
        api.create_branch(
            repo_id=output_hf_name,
            branch=run_name,
            repo_type="model",
            exist_ok=True,
            token=token,
        )
        model.push_to_hub(
            output_hf_name,
            revision=run_name,
            private=True,
            token=token,
            commit_message=commit_message,
        )
        tokenizer.push_to_hub(
            output_hf_name,
            revision=run_name,
            private=True,
            token=token,
            commit_message=commit_message,
        )
    else:
        raise ValueError(f"Unknown save_precision: {save_precision}")


if __name__ == "__main__":
    main()
