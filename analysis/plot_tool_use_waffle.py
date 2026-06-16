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
CATS = FAMILIES + ["Stopped"]
# Each square is one slice of dialogues, colored by the tool used that turn.
CAT_COLOR = {"Web": BLUE, "Linguistic": GOLD, "Expert": GRAY, "Stopped": "#dcdcdc"}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="One waffle per turn, split High vs Low-Mid.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_waffle.pdf"))
    parser.add_argument("--max_turns", type=int, default=8, help="Number of turns (waffles per row).")
    parser.add_argument("--side", type=int, default=10, help="Squares per side in each waffle.")
    parser.add_argument("--figsize", type=float, nargs=2, default=(14, 4), metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    proportions = build_proportions(repo_specs, args.limit, args.max_turns)

    fig, _ = plot_figure(proportions, args.side, args.max_turns, figsize=args.figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)
    print(f"Wrote {args.output_path}")


def build_proportions(repo_specs: list[str], limit: int | None, max_turns: int) -> dict[str, np.ndarray]:  # fmt: skip
    """Per tier, the share of dialogues using each family (or Stopped) at each turn."""
    counts = {tier: np.zeros((max_turns, len(CATS))) for tier in TIERS}
    totals = {tier: 0 for tier in TIERS}
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        tier = "High" if language in HIGH else "Low-Mid"
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        for row in dataset:
            families = get_call_families(row["agent_trace"])
            totals[tier] += 1
            for k in range(max_turns):
                cat = families[k] if k < len(families) else "Stopped"
                counts[tier][k, CATS.index(cat)] += 1
    return {tier: counts[tier] / totals[tier] for tier in TIERS}


def plot_figure(proportions: dict[str, np.ndarray], side: int, max_turns: int, figsize: tuple) -> tuple:  # fmt: skip
    """A grid of waffles: rows are tiers, columns are turns; squares colored by family."""
    fig, axes = plt.subplots(len(TIERS), max_turns, figsize=figsize, gridspec_kw={"hspace": 0.15, "wspace": 0.15})  # fmt: skip

    for r, tier in enumerate(TIERS):
        for k in range(max_turns):
            ax = axes[r, k]
            squares = []
            for cat in CATS:
                squares += [cat] * round(proportions[tier][k, CATS.index(cat)] * side * side)  # fmt: skip
            for idx, cat in enumerate(squares[: side * side]):
                ax.add_patch(Rectangle((idx % side, idx // side), 1, 1, facecolor=CAT_COLOR[cat], edgecolor="white", linewidth=0.3))  # fmt: skip
            ax.set_xlim(0, side)
            ax.set_ylim(0, side)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(str(k + 1))
            if k == 0:
                ax.set_ylabel(tier)

    fig.supxlabel("Turn #")
    handles = [Patch(facecolor=CAT_COLOR[cat], label=cat) for cat in CATS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))  # fmt: skip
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
