"""Claude did a lot of hacks here for the spacing..."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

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
    SMALL,
    MEDIUM,
    LARGE,
)

plt.rcParams.update(PLOT_CONFIG)
plt.rcParams.update({"xtick.labelsize": MEDIUM, "ytick.labelsize": MEDIUM, "legend.fontsize": MEDIUM, "axes.titlesize": LARGE})  # fmt: skip

GRAY = "#9c9591"
GOLD = "#c9a227"
TIERS = ["High", "Low-Mid"]
CATS = FAMILIES + ["Stopped"]
CAT_COLOR = {"Web": BLUE, "Linguistic": OFFWHITE, "Expert": GRAY, "Stopped": "#e6e6e6"}
TEXT_COLOR = {"Web": "white", "Linguistic": "black", "Expert": "white", "Stopped": "black"}  # fmt: skip
LABEL = {"Stopped": "<|endturn|>"}
TITLE = {"High": "High-Resource Languages", "Low-Mid": "Low-Medium Resource Languages"}
ANNOT_MIN = 0.15  # only annotate segments at least this tall


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Stacked bars of tool use per turn.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=None, help="Defaults to tool_use_turns[_by_language].pdf")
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
        ylabels = {lang: ISO3[lang] for lang in order}
        titles = None
    else:
        order = TIERS
        ylabels = None
        titles = TITLE

    suffix = "_by_language" if args.by_language else ""
    output_path = args.output_path or Path(f"analysis/outputs/tool_use_turns{suffix}.pdf")  # fmt: skip

    if args.figsize:
        figsize = tuple(args.figsize)
    elif args.by_language:
        figsize = (6, 0.9 * len(order))
    else:
        figsize = (3.3, 3.0)  # single-column width, placed 1:1
    fig, _ = plot_figure(proportions, order, ylabels, titles, args.max_turns, figsize=figsize)  # fmt: skip
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, pad_inches=0.2, bbox_inches="tight")
    print(f"Wrote {output_path}")


def build_proportions(repo_specs: list[str], limit: int | None, max_turns: int, by_language: bool) -> dict[str, np.ndarray]:  # fmt: skip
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


def plot_figure(proportions: dict[str, np.ndarray], order: list[str], ylabels: dict[str, str] | None, titles: dict[str, str] | None, max_turns: int, figsize: tuple) -> tuple:  # fmt: skip
    turns = np.arange(1, max_turns + 1)
    fig, axes = plt.subplots(len(order), sharex=True, sharey=True, figsize=figsize, gridspec_kw={"hspace": 0.75})  # fmt: skip

    for ax, group in zip(axes, order):
        bottom = np.zeros(max_turns)
        for cat in CATS:
            heights = proportions[group][:, CATS.index(cat)]
            if cat == "Stopped":
                ax.bar(turns, heights, bottom=bottom, width=1.0, color=CAT_COLOR[cat], edgecolor="#d9d9d9", linewidth=0, hatch=".....")
                ax.bar(turns, heights, bottom=bottom, width=1.0, facecolor="none", edgecolor="white", linewidth=0.5)
            else:
                ax.bar(turns, heights, bottom=bottom, width=1.0, color=CAT_COLOR[cat], edgecolor="white", linewidth=0.5)
            for x, height, base in zip(turns, heights, bottom):
                if height >= ANNOT_MIN:
                    ax.text(x, base + height / 2, f"{round(height * 100)}%", ha="center", va="center", fontsize=SMALL, color=TEXT_COLOR[cat])  # fmt: skip
            bottom += heights
        for boundary in np.arange(0.5, max_turns + 1, 1.0):
            ax.axvline(boundary, color="black", linewidth=0.8)
        ax.set_ylim(0, 1)
        ax.set_xlim(0.5, max_turns + 0.5)
        ax.set_yticks([])
        if ylabels:
            ax.set_ylabel(ylabels[group], rotation=0, ha="right", va="center")
        if titles:
            ax.set_title(titles[group], pad=14)

    # Turn numbers on top of every panel; the first reads "Turn 1", right-anchored
    # so the tick lands by the "1" while "Turn" hangs to its left.
    turn_labels = ["Turn 1"] + [str(t) for t in turns[1:]]
    nudge = ScaledTranslation(3 / 72, 0, fig.dpi_scale_trans)  # shift "Turn 1" so the tick sits under the 1
    for ax in axes:
        ax.set_xticks(turns)
        ax.xaxis.set_ticks_position("top")
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)  # fmt: skip
        ticklabels = ax.set_xticklabels(turn_labels)
        ticklabels[0].set_ha("right")
        ticklabels[0].set_transform(ticklabels[0].get_transform() + nudge)

    # Column-major + blanks: row 1 = Web/Linguistic/Expert, endturn drops under Linguistic.
    class OverlayHandler:
        def legend_artist(self, legend, orig_handle, fontsize, handlebox):
            x0, y0 = handlebox.xdescent, handlebox.ydescent
            w, h = handlebox.width, handlebox.height
            p1, p2 = orig_handle
            b1 = plt.Rectangle([x0, y0], w, h, facecolor=p1.get_facecolor(), edgecolor=p1.get_edgecolor(), hatch=p1.get_hatch(), linewidth=p1.get_linewidth(), transform=handlebox.get_transform())
            b2 = plt.Rectangle([x0, y0], w, h, facecolor=p2.get_facecolor(), edgecolor=p2.get_edgecolor(), hatch=p2.get_hatch(), linewidth=p2.get_linewidth(), transform=handlebox.get_transform())
            handlebox.add_artist(b1)
            handlebox.add_artist(b2)
            return [b1, b2]

    blank = Patch(facecolor="none", edgecolor="none")
    handles = [
        Patch(facecolor=CAT_COLOR["Web"], edgecolor="black", linewidth=0.5),
        blank,
        Patch(facecolor=CAT_COLOR["Linguistic"], edgecolor="black", linewidth=0.5),
        (Patch(facecolor=CAT_COLOR["Stopped"], edgecolor="#d9d9d9", hatch=".....", linewidth=0), Patch(facecolor="none", edgecolor="black", linewidth=0.5)),
        Patch(facecolor=CAT_COLOR["Expert"], edgecolor="black", linewidth=0.5),
        blank,
    ]
    labels = ["Web", "", "Linguistic", LABEL["Stopped"], "Expert", ""]
    fig.legend(handles=handles, labels=labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), columnspacing=1.0, handletextpad=0.4, handlelength=1.2, handler_map={tuple: OverlayHandler()})  # fmt: skip
    return fig, axes


def get_call_families(agent_trace: list) -> list[str]:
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
