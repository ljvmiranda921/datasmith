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
    OFFWHITE,
    DARK,
)

plt.rcParams.update(PLOT_CONFIG)

GRAY = "#9c9591"
CATS = FAMILIES + ["Stopped"]
# Web blue, Linguistic cream, Expert gray; white = the dialogue already ended.
CAT_COLOR = {"Web": BLUE, "Linguistic": OFFWHITE, "Expert": GRAY, "Stopped": "white"}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Defrag-style tool-call sequence per language.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_sequences.pdf"))
    parser.add_argument("--max_pos", type=int, default=8, help="Number of call positions to show.")
    parser.add_argument("--figsize", type=float, nargs=2, default=(6, 8), metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    proportions = build_proportions(repo_specs, args.limit, args.max_pos)

    fig, _ = plot_figure(proportions, args.max_pos, figsize=args.figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)
    print(f"Wrote {args.output_path}")


def build_proportions(repo_specs: list[str], limit: int | None, max_pos: int) -> dict[str, np.ndarray]:  # fmt: skip
    """Per language, the family proportions at each call position (with a stopped band)."""
    proportions = {}
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        sequences = [get_call_families(row["agent_trace"]) for row in dataset]
        counts = np.zeros((max_pos, len(CATS)))
        for k in range(max_pos):
            for seq in sequences:
                cat = seq[k] if k < len(seq) else "Stopped"
                counts[k, CATS.index(cat)] += 1
        proportions[language] = counts / len(sequences)
    return proportions


def plot_figure(proportions: dict[str, np.ndarray], max_pos: int, figsize: tuple) -> tuple:  # fmt: skip
    """One stacked strip per language (high to low resource); x is call position."""
    order = sorted(proportions, key=lambda lang: (0 if lang in HIGH else 1, -RESOURCE_CLASS[lang], lang))  # fmt: skip
    positions = np.arange(1, max_pos + 1)
    fig, axes = plt.subplots(nrows=len(order), sharex=True, figsize=figsize, gridspec_kw={"hspace": 0.3})  # fmt: skip

    for ax, language in zip(axes, order):
        bottom = np.zeros(max_pos)
        for ci, cat in enumerate(CATS):
            ax.bar(positions, proportions[language][:, ci], bottom=bottom, width=1.0, color=CAT_COLOR[cat], linewidth=0)  # fmt: skip
            bottom += proportions[language][:, ci]
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(ISO3[language], rotation=0, ha="right", va="center")
        ax.set_xlim(0.5, max_pos + 0.5)

    axes[-1].set_xlabel("Call position")
    axes[-1].set_xticks(positions)
    handles = [Patch(facecolor=CAT_COLOR[cat], edgecolor=DARK, label=cat) for cat in CATS]  # fmt: skip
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
