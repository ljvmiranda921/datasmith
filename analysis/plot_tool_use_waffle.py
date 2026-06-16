import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.patches import Patch

from analysis.utils import (
    PLOT_CONFIG,
    LOW_MID,
    HIGH,
    RESOURCE_CLASS,
    ISO3,
    TOOL_FAMILY,
    FAMILIES,
    BLUE,
    SMALL,
)

plt.rcParams.update(PLOT_CONFIG)

GRAY = "#9c9591"
GOLD = "#c9a227"
TIERS = ["High", "Low-Mid"]
CATS = FAMILIES + ["Stopped"]
# Each bar segment is a share of dialogues, colored by the tool used that turn.
CAT_COLOR = {"Web": BLUE, "Linguistic": GOLD, "Expert": GRAY, "Stopped": "#e6e6e6"}
TEXT_COLOR = {"Web": "white", "Linguistic": "black", "Expert": "white", "Stopped": "black"}  # fmt: skip
LABEL = {"Stopped": "<|endturn|>"}  # fancy legend label
ANNOT_MIN = 0.10  # only annotate segments at least this tall


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Stacked bars of tool use per turn.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_turns.pdf"))
    parser.add_argument("--max_turns", type=int, default=8, help="Number of turns (bars per panel).")
    parser.add_argument("--by_language", action="store_true", help="One panel per language instead of per tier.")
    parser.add_argument("--figsize", type=float, nargs=2, default=None, metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    proportions = build_proportions(repo_specs, args.limit, args.max_turns, args.by_language)  # fmt: skip

    if args.by_language:
        order = sorted(proportions, key=lambda lang: (0 if lang in HIGH else 1, -RESOURCE_CLASS[lang], lang))  # fmt: skip
        labels = {lang: ISO3[lang] for lang in order}
    else:
        order = TIERS
        labels = {tier: tier for tier in TIERS}

    figsize = tuple(args.figsize) if args.figsize else (6, max(3, 0.9 * len(order)))
    fig, _ = plot_figure(proportions, order, labels, args.max_turns, figsize=figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path, pad_inches=0.2, bbox_inches="tight")
    print(f"Wrote {args.output_path}")


def build_proportions(repo_specs: list[str], limit: int | None, max_turns: int, by_language: bool) -> dict[str, np.ndarray]:  # fmt: skip
    """Per group (tier, or language if by_language), share of dialogues using each family (or Stopped) at each turn."""  # fmt: skip
    counts, totals = {}, {}
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        group = language if by_language else ("High" if language in HIGH else "Low-Mid")  # fmt: skip
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        if group not in counts:
            counts[group] = np.zeros((max_turns, len(CATS)))
            totals[group] = 0
        for row in dataset:
            families = get_call_families(row["agent_trace"])
            totals[group] += 1
            for k in range(max_turns):
                cat = families[k] if k < len(families) else "Stopped"
                counts[group][k, CATS.index(cat)] += 1
    return {group: counts[group] / totals[group] for group in counts}


def plot_figure(proportions: dict[str, np.ndarray], order: list[str], labels: dict[str, str], max_turns: int, figsize: tuple) -> tuple:  # fmt: skip
    """One stacked-bar panel per group: x is the turn, bars split by family (+ Stopped)."""
    turns = np.arange(1, max_turns + 1)
    fig, axes = plt.subplots(len(order), sharex=True, sharey=True, figsize=figsize, gridspec_kw={"hspace": 0.25})  # fmt: skip

    for ax, group in zip(axes, order):
        bottom = np.zeros(max_turns)
        for cat in CATS:
            heights = proportions[group][:, CATS.index(cat)]
            ax.bar(turns, heights, bottom=bottom, width=1.0, color=CAT_COLOR[cat], edgecolor="white", linewidth=0.5)  # fmt: skip
            for x, height, base in zip(turns, heights, bottom):
                if height >= ANNOT_MIN:
                    ax.text(x, base + height / 2, f"{round(height * 100)}%", ha="center", va="center", fontsize=SMALL, color=TEXT_COLOR[cat])  # fmt: skip
            bottom += heights
        for boundary in np.arange(0.5, max_turns + 1, 1.0):
            ax.axvline(boundary, color="black", linewidth=0.8)
        ax.set_ylim(0, 1)
        ax.set_xlim(0.5, max_turns + 0.5)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", "50%", "100%"])
        ax.set_ylabel(labels[group], rotation=0, ha="right", va="center")

    for ax in axes:
        ax.tick_params(bottom=False, labelbottom=False)
    axes[0].set_xticks(turns)
    axes[0].xaxis.tick_top()
    axes[0].set_xticklabels([f"Turn {t}" for t in turns])

    handles = [Patch(facecolor=CAT_COLOR[cat], label=LABEL.get(cat, cat)) for cat in CATS]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))  # fmt: skip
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
