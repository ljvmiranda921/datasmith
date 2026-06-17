import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.patches import Patch, Rectangle

from analysis.utils import (
    PLOT_CONFIG,
    LOW_MID,
    HIGH,
    TOOL_FAMILY,
    FAMILIES,
    BLUE,
)

plt.rcParams.update(PLOT_CONFIG)

GRAY = "#9c9591"
GOLD = "#c9a227"
TIERS = ["High", "Low-Mid"]
# Each square is colored by the dialogue's most-used tool family.
CAT_COLOR = {"Web": BLUE, "Linguistic": GOLD, "Expert": GRAY}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Waffle histogram of research depth by tier.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/research_depth.pdf"))
    parser.add_argument("--max_depth", type=int, default=8, help="Tool-call counts above this fold into the last bin.")
    parser.add_argument("--width", type=int, default=4, help="Squares per row within a depth column.")
    parser.add_argument("--per_square", type=int, default=None, help="Dialogues per square (auto if unset).")
    parser.add_argument("--figsize", type=float, nargs=2, default=(12, 4), metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    counts = build_depth_counts(repo_specs, args.limit, args.max_depth)

    max_bin = max(counts[tier][d].sum() for tier in TIERS for d in range(1, args.max_depth + 1))  # fmt: skip
    per_square = args.per_square or max(1, round(max_bin / (args.width * 10)))
    print(f"1 square = {per_square} dialogues")

    fig, _ = plot_figure(counts, per_square, args.width, args.max_depth, figsize=args.figsize)  # fmt: skip
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)
    print(f"Wrote {args.output_path}")


def build_depth_counts(repo_specs: list[str], limit: int | None, max_depth: int) -> dict[str, np.ndarray]:  # fmt: skip
    """Per tier, count dialogues by research depth (# tool calls) and dominant family."""
    counts = {tier: np.zeros((max_depth + 1, len(FAMILIES))) for tier in TIERS}
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        tier = "High" if language in HIGH else "Low-Mid"
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        for row in dataset:
            families = get_call_families(row["agent_trace"])
            if not families:
                continue
            depth = min(len(families), max_depth)
            counts[tier][depth, FAMILIES.index(max(FAMILIES, key=families.count))] += 1  # fmt: skip
    return counts


def plot_figure(counts: dict[str, np.ndarray], per_square: int, width: int, max_depth: int, figsize: tuple) -> tuple:  # fmt: skip
    """One waffle row per tier: x is research depth (1..max), squares colored by family."""
    fig, axes = plt.subplots(nrows=2, sharex=True, sharey=True, figsize=figsize, gridspec_kw={"hspace": 0.2})  # fmt: skip
    max_rows = 0

    for ax, tier in zip(axes, TIERS):
        for depth in range(1, max_depth + 1):
            squares = []
            for family in FAMILIES:
                n = int(round(counts[tier][depth, FAMILIES.index(family)] / per_square))
                squares += [CAT_COLOR[family]] * n
            x0 = (depth - 1) * (width + 1)
            for idx, color in enumerate(squares):
                ax.add_patch(Rectangle((x0 + idx % width, idx // width), 1, 1, facecolor=color, edgecolor="white", linewidth=0.5))  # fmt: skip
            max_rows = max(max_rows, -(-len(squares) // width))
        ax.set_ylabel(tier, rotation=90)
        ax.set_aspect("equal")

    for ax in axes:
        ax.set_ylim(0, max_rows)
        ax.set_yticks([])
    axes[-1].set_xticks([(depth - 1) * (width + 1) + width / 2 - 0.5 for depth in range(1, max_depth + 1)])  # fmt: skip
    axes[-1].set_xticklabels(range(1, max_depth + 1))
    axes[-1].set_xlabel("Research depth (number of tool calls)")

    handles = [Patch(facecolor=CAT_COLOR[family], label=family) for family in FAMILIES]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    return fig, axes


def get_call_families(agent_trace: list) -> list[str]:
    """Ordered tool families for each tool call in a trajectory."""
    steps = agent_trace
    if agent_trace and "role" in agent_trace[0]:
        steps = [step for turn in agent_trace for step in turn["trace"]]
    families = []
    for step in steps:
        if step["type"] != "tool_call":
            continue
        family = TOOL_FAMILY.get(step["name"])
        if family:
            families.append(family)
    return families


if __name__ == "__main__":
    main()
