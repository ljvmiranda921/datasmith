import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import Dataset, load_dataset

from analysis.utils import PLOT_CONFIG, LOW_MID, HIGH, TOOL_FAMILY, FAMILIES, BLUE

plt.rcParams.update(PLOT_CONFIG)

# Web is solid blue; the others are white with blue hatching. Edges + hatches blue.
FAMILY_FACE = {"Web": BLUE, "Linguistic": "white", "Expert": "white"}
FAMILY_HATCH = {"Web": "", "Linguistic": "//", "Expert": ".."}
EDGE_COLOR = BLUE


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Plot tool calls per language.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")  # fmt: skip
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_by_language.pdf"))  # fmt: skip
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick test runs.")  # fmt: skip
    parser.add_argument("--figsize", type=float, nargs=2, default=(5, 5), metavar=("W", "H"), help="Figure size in inches.")  # fmt: skip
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

    fig, _ = plot_figure(averages, languages, figsize=args.figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)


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


def plot_figure(averages: dict, languages: list, figsize: tuple = (5, 5)):
    """Draw stacked bars grouped by resource tier; return the figure and axes."""
    high = sorted(lang for lang in languages if lang in HIGH)
    low_mid = sorted(lang for lang in languages if lang in LOW_MID)
    ordered = high + low_mid

    # x positions: high block, a gap, then the low/mid block.
    positions, x = [], 0.0
    for i in range(len(ordered)):
        if high and low_mid and i == len(high):
            x += 1.0  # gap between the two tiers
        positions.append(x)
        x += 1.0

    fig, ax = plt.subplots(figsize=(5, 5))
    bottoms = [0.0] * len(ordered)
    for family in FAMILIES:
        heights = [averages[lang][family] for lang in ordered]
        ax.bar(positions, heights, bottom=bottoms, label=family, color=FAMILY_FACE[family], hatch=FAMILY_HATCH[family], edgecolor=EDGE_COLOR, linewidth=1.0)  # fmt: skip
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_xticks(positions)
    ax.set_xticklabels(ordered, rotation=45, ha="right")
    ax.set_ylabel("Avg. tool calls per dialogue")

    # Tier labels centered above each block.
    trans = ax.get_xaxis_transform()
    if high:
        ax.text(sum(positions[: len(high)]) / len(high), 1.02, "High Resource", ha="center", va="bottom", transform=trans)  # fmt: skip
    if low_mid:
        ax.text(sum(positions[len(high):]) / len(low_mid), 1.02, "Low-Mid Resource", ha="center", va="bottom", transform=trans)  # fmt: skip

    ax.legend(title="Tool family", frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.30))  # fmt: skip
    return fig, ax


if __name__ == "__main__":
    main()
