import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import Dataset, load_dataset

from analysis.utils import PLOT_CONFIG, LOW_MID, HIGH, TOOL_FAMILY, FAMILIES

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

    default_repo_ids = [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in LOW_MID + HIGH]  # fmt: skip

    for args_repo_id in args.repo_id or default_repo_ids:
        repo_id, language = args_repo_id.split("::")
        languages.append(language)
        dataset = load_dataset(repo_id, split="train")

        if args.limit:
            dataset = dataset.select(range(min(args.limit, len(dataset))))
        averages[language], n = get_average_tool_calls_per_family(dataset, unknown_tools)  # fmt: skip
        summary = ", ".join(f"{family}={averages[language][family]:.2f}" for family in FAMILIES)  # fmt: skip
        print(f"\t{language}: {n} dialogues, {summary}")

    if unknown_tools:
        print(f"Skipped unknown tools: {sorted(unknown_tools)}")

    fig, ax = plot_figure(averages, languages)


def get_average_tool_calls_per_family(dataset: "Dataset", unknown_tools: dict):
    """Tally tool calls per family and divide by the number of dialogues."""
    totals = {family: 0 for family in FAMILIES}
    for row in dataset:
        agent_trace = row["agent_trace"]
        if agent_trace and "role" in agent_trace[0]:
            steps = [step for turn in agent_trace for step in turn["trace"]]
        else:
            steps = agent_trace
        for step in steps:
            if step["type"] != "tool_call":
                continue
            family = TOOL_FAMILY.get(step["name"])
            if family is None:
                unknown_tools.add(step["name"])
                continue
            totals[family] += 1

    n_dialogues = len(dataset)
    averages = {family: totals[family] / n_dialogues for family in FAMILIES}
    return averages, n_dialogues


if __name__ == "__main__":
    main()
