import argparse
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from smith.utils.dataloader import is_valid_conversation

TABLE_ORDER = ["Arabic", "German", "French", "Spanish", "Japanese", "Czech", "Indonesian", "Tagalog", "Cebuano", "Swahili", "Yoruba"]  # fmt: skip


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Compute per-language dataset statistics (turns, lexical diversity, token counts) for the gsd-smith datasets.")
    parser.add_argument("--input_dataset_prefix", default="ljvmiranda921/gsd-smith-", help="Prefix for per-language datasets.")
    parser.add_argument("--languages", nargs="+", default=TABLE_ORDER, help="Languages to report, in table order.")
    parser.add_argument("--tokenizer", default="google/gemma-3-27b-it", help="HuggingFace tokenizer for token counts and lexical diversity.")
    parser.add_argument("--distinct_mode", choices=["per_dialogue", "corpus"], default="corpus", help="Average distinct-n within each dialogue, or pool all assistant turns per language.")
    parser.add_argument("--sample_size", type=int, default=5000, help="Subsample this many valid dialogues per language for comparable statistics.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
    parser.add_argument("--output_path", type=Path, default=None, help="Optional file to write the filled LaTeX rows.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = random.Random(args.seed)

    header = "| Language | Rounds | Distinct-1 | Distinct-2 | User Tokens | Assistant Tokens |"
    rows = [header, "| --- | --- | --- | --- | --- | --- |"]
    for language in args.languages:
        dataset = list(load_dataset(f"{args.input_dataset_prefix}{language}", split="train"))  # fmt: skip
        dataset = [row for row in dataset if is_valid_conversation(row["messages"])]
        if len(dataset) > args.sample_size:
            dataset = rng.sample(dataset, args.sample_size)
        rounds = get_avg_rounds(dataset)
        distinct_1 = get_distinct_n(dataset, 1, tokenizer, "per_dialogue")
        distinct_2 = get_distinct_n(dataset, 2, tokenizer, args.distinct_mode)
        user_tokens = get_avg_tokens(dataset, "user", tokenizer)
        assistant_tokens = get_avg_tokens(dataset, "assistant", tokenizer)
        rows.append(f"| {language} | {rounds:.2f} | {distinct_1:.3f} | {distinct_2:.3f} | {user_tokens:.1f} | {assistant_tokens:.1f} |")  # fmt: skip
        print(f"\t{language}: {len(dataset)} rows, {rounds:.2f} rounds, distinct-1 {distinct_1:.3f}, distinct-2 {distinct_2:.3f}, tokens {user_tokens:.1f}/{assistant_tokens:.1f}")  # fmt: skip

    for row in rows:
        print(row)
    if args.output_path:
        args.output_path.write_text("\n".join(rows) + "\n")
        print(f"Wrote {args.output_path}")


def get_avg_rounds(dataset: list) -> float:
    rounds = [len(row["messages"]) // 2 for row in dataset]
    return sum(rounds) / len(rounds)


def get_distinct_n(
    dataset: list, n: int, tokenizer: PreTrainedTokenizerBase, mode: str
) -> float:
    per_dialogue = []
    pooled_ngrams: Counter = Counter()
    pooled_total = 0
    for row in dataset:
        tokens = []
        for message in row["messages"]:
            if message["role"] == "assistant":
                tokens.extend(tokenizer.encode(message["content"], add_special_tokens=False))  # fmt: skip
        ngrams = list(zip(*(tokens[i:] for i in range(n))))
        if not ngrams:
            continue
        pooled_ngrams.update(ngrams)
        pooled_total += len(ngrams)
        per_dialogue.append(len(set(ngrams)) / len(ngrams))
    if mode == "corpus":
        return len(pooled_ngrams) / pooled_total
    return sum(per_dialogue) / len(per_dialogue)


def get_avg_tokens(
    dataset: list, role: str, tokenizer: PreTrainedTokenizerBase
) -> float:
    counts = [
        len(tokenizer.encode(message["content"], add_special_tokens=False))
        for row in dataset
        for message in row["messages"]
        if message["role"] == role
    ]
    return sum(counts) / len(counts)


if __name__ == "__main__":
    main()
