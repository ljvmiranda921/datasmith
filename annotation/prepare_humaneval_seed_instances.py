"""As it turns out, there's not a lot of overlap between the seed instances for each of the three systems
So what I'm doing here is to get some instances that Smith has already generated on, and re-gen the teacher and translate pipelines.
"""

import argparse
import random
from pathlib import Path

from datasets import load_dataset

from analysis.utils import HIGH, LOW_MID
from smith.utils.dataloader import push_jsonl_to_hub, write_jsonl


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Sample seed instances per language from gsd-smith and build the gsd-seed-humaneval dataset (one config per language).")
    parser.add_argument("--languages", nargs="+", default=LOW_MID + HIGH, help="Languages to sample. Defaults to all 11.")
    parser.add_argument("--owner", default="ljvmiranda921", help="HuggingFace user or org that owns the datasets.")
    parser.add_argument("--seed_repo", default="ljvmiranda921/gsd-seed-english", help="Master English seed pool to pull full rows from.")
    parser.add_argument("--output_repo", default="ljvmiranda921/gsd-seed-humaneval", help="Destination repo; each language becomes a config.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/humaneval_seed"), help="Directory for the per-language JSONL files.")
    parser.add_argument("--sample_size", type=int, default=500, help="Number of source_ids to sample per language.")
    parser.add_argument("--random_seed", type=int, default=42, help="Seed for the random sampler.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    random.seed(args.random_seed)

    seed_pool = load_dataset(args.seed_repo, split="train")
    index_by_source_id = {source_id: i for i, source_id in enumerate(seed_pool["source_id"])}  # fmt: skip
    print(f"Loaded {len(seed_pool)} seed rows from {args.seed_repo}")

    for language in args.languages:
        source_ids = sample_smith_source_ids(args.owner, language, index_by_source_id, args.sample_size)  # fmt: skip
        rows = seed_pool.select([index_by_source_id[s] for s in source_ids]).to_list()
        jsonl_path = args.output_dir / f"{language}.jsonl"
        write_jsonl(rows, jsonl_path)
        push_jsonl_to_hub(jsonl_path, args.output_repo, config_name=language)


def sample_smith_source_ids(
    owner: str, language: str, seed_index: dict[str, int], sample_size: int
) -> list[str]:
    smith = load_dataset(f"{owner}/gsd-smith-{language}", split="train")
    candidates = sorted(set(smith["source_id"]) & seed_index.keys())
    print(f"\t{language}: {len(candidates)} source_ids present in both gsd-smith and the seed pool")  # fmt: skip
    return random.sample(candidates, sample_size)


if __name__ == "__main__":
    main()
