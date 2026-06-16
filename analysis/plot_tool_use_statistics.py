import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import load_dataset

from analysis.utils import PLOT_CONFIG, LOW_MID, HIGH

plt.rcParams.update(PLOT_CONFIG)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Plot tool calls per language.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")  # fmt: skip
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_by_language.pdf"))  # fmt: skip
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick test runs.")  # fmt: skip
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    averages = {}
    languages = []
    unknown_tools = set()

    default_repo_ids = [
        f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in LOW_MID + HIGH
    ]

    for args_repo_id in args.repo_id or default_repo_ids:
        repo_id, language = args_repo_id.split("::")
        languages.append(language)
        dataset = load_dataset(repo_id, split="train")

        if args.limit:
            dataset = dataset.select(range(min(args.limit, len(dataset))))


if __name__ == "__main__":
    main()
