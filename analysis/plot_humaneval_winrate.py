import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

from analysis.utils import BLUE, DARK, HIGH, MEDIUM, PLOT_CONFIG, RESOURCE_CLASS

TEACHER_COLOR = "#f8ecda"
TIE_COLOR = "#c4c4c4"
SMITH_COLOR = BLUE


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Plot human evaluation win rates as a diverging bar chart.")
    parser.add_argument("--input_dataset", type=str, default="ljvmiranda921/gsd-humaneval-annotations")
    parser.add_argument("--exclude_annotators", nargs="*", default=["test123"])
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/humaneval_winrate.pdf"))
    parser.add_argument("--figsize", type=float, nargs=2, default=[3.5, 3.5], metavar=("W", "H"))
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    plt.rcParams.update(PLOT_CONFIG)

    ds = load_dataset(args.input_dataset, split="train")
    df = pd.DataFrame(ds)
    df = df[~df["annotator_id"].isin(set(args.exclude_annotators or []))]

    rates = compute_winrates(df)
    plot_diverging_bars(rates, args.output_path, tuple(args.figsize))


def compute_winrates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, group in df.groupby("language"):
        if lang not in RESOURCE_CLASS:
            continue
        n = len(group)
        winners = group["winner_system"].value_counts()
        s = winners.get("smith", 0) / n * 100
        t = winners.get("teacher", 0) / n * 100
        tie = 100 - s - t
        rows.append({"language": lang, "smith": s, "teacher": t, "tie": tie, "n": n})
    rates = pd.DataFrame(rows)
    rates["resource"] = rates["language"].apply(lambda x: 1 if x in HIGH else 0)
    rates = rates.sort_values(["resource", "language"], ascending=[False, True])
    return rates


def plot_diverging_bars(
    rates: pd.DataFrame, output_path: Path, figsize: tuple[float, float] = (4.5, 3.5)
):
    fig, ax = plt.subplots(figsize=figsize)

    languages = rates["language"].tolist()
    resources = rates["resource"].tolist()

    gap = 0.4
    y_positions = []
    offset = 0
    prev_rc = resources[0]
    for rc in resources:
        if rc != prev_rc:
            offset += gap
            prev_rc = rc
        y_positions.append(offset)
        offset += 1

    smith = rates["smith"].values
    teacher = rates["teacher"].values
    tie = rates["tie"].values

    ax.barh(
        y_positions,
        tie,
        left=-tie / 2,
        color=TIE_COLOR,
        edgecolor="black",
        linewidth=0.5,
        label="Tie",
        height=0.7,
    )
    ax.barh(
        y_positions,
        smith,
        left=-(tie / 2 + smith),
        color=SMITH_COLOR,
        edgecolor="black",
        linewidth=0.5,
        label="DataSmith",
        height=0.7,
    )
    ax.barh(
        y_positions,
        teacher,
        left=tie / 2,
        color=TEACHER_COLOR,
        edgecolor="black",
        linewidth=0.5,
        label="Teacher",
        height=0.7,
    )

    for i, (s, t, n) in enumerate(zip(smith, teacher, tie)):
        s_left = -(n / 2 + s)
        t_right = n / 2 + t
        if s >= 20:
            ax.text(
                s_left + 1,
                y_positions[i],
                f"{s:.0f}%",
                va="center",
                ha="left",
                fontsize=7,
                color="white",
            )
        elif s > 0:
            ax.text(
                s_left - 2,
                y_positions[i],
                f"{s:.0f}%",
                va="center",
                ha="right",
                fontsize=7,
                color=DARK,
            )
        if t >= 20:
            ax.text(
                t_right - 1,
                y_positions[i],
                f"{t:.0f}%",
                va="center",
                ha="right",
                fontsize=7,
                color=DARK,
            )
        elif t > 0:
            ax.text(
                t_right + 2,
                y_positions[i],
                f"{t:.0f}%",
                va="center",
                ha="left",
                fontsize=7,
                color=DARK,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(languages, fontsize=MEDIUM)
    ax.axvline(0, color=DARK, linewidth=0.5)
    ax.set_xlim(-105, 105)

    ticks = [-100, -75, -50, -25, 0, 25, 50, 75, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{abs(t)}" for t in ticks])
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Win rate (%)")

    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("DataSmith"), labels.index("Teacher"), labels.index("Tie")]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower right",
        frameon=False,
        fontsize=7,
    )
    ax.invert_yaxis()

    for spine in ax.spines.values():
        spine.set_visible(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    print(f"Saved to {output_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
