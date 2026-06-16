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
    RESOURCE_CLASS,
    ISO3,
    TOOL_FAMILY,
    FAMILIES,
    BLUE,
)

plt.rcParams.update(PLOT_CONFIG)

GRAY = "#9c9591"
GOLD = "#c9a227"  # cream is invisible in a grid cell, so Linguistic gets a darker gold
CAT_COLOR = {"Web": BLUE, "Linguistic": GOLD, "Expert": GRAY}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Defrag-style tool-call sequence per language.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_sequences.pdf"))
    parser.add_argument("--max_pos", type=int, default=8, help="Number of call positions to show.")
    parser.add_argument("--figsize", type=float, nargs=2, default=(7, 5), metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    mixes = build_active_mix(repo_specs, args.limit, args.max_pos)

    fig, _ = plot_figure(mixes, args.max_pos, figsize=args.figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)
    print(f"Wrote {args.output_path}")


def build_active_mix(repo_specs: list[str], limit: int | None, max_pos: int) -> dict[str, np.ndarray]:  # fmt: skip
    """Per language, the family mix among dialogues still calling a tool at each turn.

    Each row sums to 1 over the families (depth dropped); turns with no active
    dialogue are NaN. Keeping the full mix lets a later version set cell alpha to
    the rank-1 share.
    """
    mixes = {}
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        sequences = [get_call_families(row["agent_trace"]) for row in dataset]
        counts = np.zeros((max_pos, len(FAMILIES)))
        for k in range(max_pos):
            for seq in sequences:
                if k < len(seq):
                    counts[k, FAMILIES.index(seq[k])] += 1
        active = counts.sum(axis=1)
        mix = np.full((max_pos, len(FAMILIES)), np.nan)
        mix[active > 0] = counts[active > 0] / active[active > 0, None]
        mixes[language] = mix
    return mixes


def plot_figure(mixes: dict[str, np.ndarray], max_pos: int, figsize: tuple) -> tuple:
    """Grid: rows are languages (high to low resource); each cell is the turn's most-used family."""  # fmt: skip
    order = sorted(mixes, key=lambda lang: (0 if lang in HIGH else 1, -RESOURCE_CLASS[lang], lang))  # fmt: skip
    fig, ax = plt.subplots(figsize=figsize)

    for i, language in enumerate(order):
        for k in range(max_pos):
            row = mixes[language][k]
            if np.isnan(row[0]):
                continue
            family = FAMILIES[int(np.argmax(row))]
            ax.add_patch(Rectangle((k + 0.5, i), 1, 1, facecolor=CAT_COLOR[family], edgecolor="white", linewidth=0.5))  # fmt: skip

    ax.set_xlim(0.5, max_pos + 0.5)
    ax.set_ylim(0, len(order))
    ax.invert_yaxis()
    ax.set_yticks([i + 0.5 for i in range(len(order))])
    ax.set_yticklabels([ISO3[language] for language in order])
    ax.set_xticks(range(1, max_pos + 1))
    ax.set_xlabel("Turn #")

    handles = [Patch(facecolor=CAT_COLOR[family], label=family) for family in FAMILIES]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    return fig, ax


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
