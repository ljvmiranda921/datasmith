import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.colors import LinearSegmentedColormap
from tabulate import tabulate

from analysis.utils import BLUE, DARK, HIGH, ISO3, LOW_MID, PLOT_CONFIG, SMALL

plt.rcParams.update(PLOT_CONFIG)

CRITERIA = ["evidence_groundedness", "information_density", "research_efficiency"]
LEVELS = [1, 2, 3, 4, 5]
LEVEL_COLORS = LinearSegmentedColormap.from_list("chia", ["#dfe5ff", BLUE])(np.linspace(0, 1, 5))  # fmt: skip
CRITERION_COLORS = {"evidence_groundedness": BLUE, "information_density": "#9c9591", "research_efficiency": "#c9a227"}  # fmt: skip
OUTPUT_DIR = Path("analysis/outputs")


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Radar chart for the languages")
    parser.add_argument("--repo_id_prefix", type=str, default="ljvmiranda921/gsd-judgelm-traj-", help="Prefix to download datasets from per language.")
    parser.add_argument("--plot_by_resource", action="store_true", help="Creates two spider charts for each resource level.")
    parser.add_argument("--plot_by_language_overall", action="store_true", help="The radar charts are for each language, and only plots the overall score.")
    parser.add_argument("--plot_distribution", action="store_true", help="Stacked bar of the 1-5 score distribution per criterion, pooled across languages.")
    parser.add_argument("--table", action="store_true", help="Print a language-by-criterion table of mean scores (and write LaTeX).")
    parser.add_argument("--plot_dots", action="store_true", help="Dot plot of mean score per criterion, one row per language.")
    parser.add_argument("--plot_heatmap", action="store_true", help="Heatmap of mean scores: languages by criteria, annotated with values.")
    parser.add_argument("--limit", type=int, help="Number of instances to compute the metrics upon.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores(args.repo_id_prefix, args.limit)

    if args.plot_by_resource:
        plot_by_resource(scores)
    if args.plot_by_language_overall:
        plot_by_language_overall(scores)
    if args.plot_distribution:
        plot_distribution(scores)
    if args.table:
        make_table(scores)
    if args.plot_dots:
        plot_dots(scores)
    if args.plot_heatmap:
        plot_heatmap(scores)


def load_scores(repo_id_prefix: str, limit: int | None) -> dict[str, dict[str, list]]:
    scores = {}
    for language in HIGH + LOW_MID:
        repo_id = f"{repo_id_prefix}{language}"
        try:
            dataset = load_dataset(repo_id, split="train")
        except Exception as e:
            print(f"Warning: skipping {language}, could not load {repo_id} ({type(e).__name__})")  # fmt: skip
            continue
        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))
        rows = [row for row in dataset if row.get("scores")]
        if not rows:
            print(f"Warning: {language} has no scored rows in {repo_id}")
            continue
        per_criterion = {c: [int(row["scores"][c]["score"]) for row in rows] for c in CRITERIA}  # fmt: skip
        per_criterion["overall"] = [row["overall"] for row in rows if row.get("overall") is not None]  # fmt: skip
        scores[language] = per_criterion
        print(f"Loaded {language}: {len(rows)} scored rows")
    return scores


def make_table(scores: dict[str, dict[str, list]]) -> None:
    headers = ["Language"] + [c.replace("_", " ").title() for c in CRITERIA] + ["Overall"]  # fmt: skip
    rows = []
    for language in HIGH + LOW_MID:
        if language not in scores:
            continue
        means = [np.mean(scores[language][c]) for c in CRITERIA]
        overall = np.mean(scores[language]["overall"])
        rows.append([language, *[f"{m:.2f}" for m in means], f"{overall:.2f}"])
    print(tabulate(rows, headers=headers, tablefmt="github"))
    output_path = OUTPUT_DIR / "traj_scores_table.tex"
    output_path.write_text(tabulate(rows, headers=headers, tablefmt="latex_booktabs"))
    print(f"Wrote {output_path}")


def plot_heatmap(scores: dict[str, dict[str, list]]) -> None:
    languages = [language for language in HIGH + LOW_MID if language in scores]
    if not languages:
        print("Warning: no language scores to plot")
        return
    col_labels = [c.replace("_", "\n").title() for c in CRITERIA]
    matrix = np.array([[float(np.mean(scores[language][c])) for c in CRITERIA] for language in languages])  # fmt: skip

    fig, ax = plt.subplots(figsize=(4.0, 4.6))
    cmap = LinearSegmentedColormap.from_list("chia", ["#ffffff", BLUE])
    image = ax.imshow(matrix, cmap=cmap, vmin=matrix.min(), vmax=matrix.max(), aspect="auto")  # fmt: skip

    threshold = (matrix.min() + matrix.max()) / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=SMALL, color="white" if value > threshold else DARK)  # fmt: skip

    n_high = sum(1 for language in languages if language in HIGH)
    if 0 < n_high < len(languages):
        ax.axhline(n_high - 0.5, color="black", linewidth=1)
    ax.set_xticks(range(len(CRITERIA)))
    ax.set_xticklabels(col_labels)
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
    ax.set_yticks(range(len(languages)))
    ax.set_yticklabels([ISO3[language] for language in languages])
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.7, pad=0.06, label="Mean score")  # fmt: skip
    output_path = OUTPUT_DIR / "traj_scores_heatmap.pdf"
    fig.savefig(output_path)
    print(f"Wrote {output_path}")


def plot_dots(scores: dict[str, dict[str, list]]) -> None:
    languages = [language for language in HIGH + LOW_MID if language in scores]
    if not languages:
        print("Warning: no language scores to plot")
        return
    positions = list(range(len(languages)))

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for row, language in enumerate(languages):
        values = [float(np.mean(scores[language][c])) for c in CRITERIA]
        ax.plot([min(values), max(values)], [row, row], color="#e0ddd9", linewidth=1.5, zorder=1)  # fmt: skip
    for criterion in CRITERIA:
        xs = [float(np.mean(scores[language][criterion])) for language in languages]
        ax.scatter(xs, positions, color=CRITERION_COLORS[criterion], s=32, zorder=3, label=criterion.replace("_", " ").title())  # fmt: skip

    n_high = sum(1 for language in languages if language in HIGH)
    if 0 < n_high < len(languages):
        ax.axhline(n_high - 0.5, color="black", linewidth=0.6, linestyle="--")
    ax.set_yticks(positions)
    ax.set_yticklabels([ISO3[language] for language in languages])
    ax.invert_yaxis()
    ax.set_xlabel("Mean judge score")
    ax.legend(frameon=False, loc="lower right")
    output_path = OUTPUT_DIR / "traj_scores_dots.pdf"
    fig.savefig(output_path)
    print(f"Wrote {output_path}")


def plot_distribution(scores: dict[str, dict[str, list]]) -> None:
    pooled = {c: [s for language in scores for s in scores[language][c]] for c in CRITERIA}  # fmt: skip
    criteria = [c for c in CRITERIA if pooled[c]]
    if not criteria:
        print("Warning: no scores to plot")
        return
    labels = [c.replace("_", " ").title() for c in criteria]

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    lefts = np.zeros(len(criteria))
    for level in LEVELS:
        widths = [100 * pooled[c].count(level) / len(pooled[c]) for c in criteria]
        ax.barh(labels, widths, left=lefts, color=LEVEL_COLORS[level - 1], edgecolor="white", linewidth=0.5, label=str(level))  # fmt: skip
        for row, (width, left) in enumerate(zip(widths, lefts)):
            if width >= 6:
                color = "white" if level >= 4 else DARK
                ax.text(left + width / 2, row, f"{width:.0f}", ha="center", va="center", fontsize=SMALL, color=color)  # fmt: skip
        lefts += widths

    ax.set_xlim(0, 100)
    ax.set_xlabel("% of trajectories")
    ax.invert_yaxis()
    ax.legend(title="Score", ncol=5, bbox_to_anchor=(0.5, 1.18), loc="center", frameon=False, columnspacing=1.0, handletextpad=0.4)  # fmt: skip
    output_path = OUTPUT_DIR / "traj_scores_distribution.pdf"
    fig.savefig(output_path)
    print(f"Wrote {output_path}")


def plot_by_resource(scores: dict[str, dict[str, list]]) -> None:
    labels = [c.replace("_", " ").title() for c in CRITERIA]
    for name, languages in (("High", HIGH), ("Low-Mid", LOW_MID)):
        present = [language for language in languages if language in scores]
        if not present:
            print(f"Warning: no data for {name}-resource languages, skipping")
            continue
        values = [float(np.mean([s for language in present for s in scores[language][c]])) for c in CRITERIA]  # fmt: skip
        fig = plot_radar(labels, values, title=f"{name}-resource")
        output_path = OUTPUT_DIR / f"traj_scores_{name.lower().replace('-', '_')}.pdf"
        fig.savefig(output_path)
        print(f"Wrote {output_path}")


def plot_by_language_overall(scores: dict[str, dict[str, list]]) -> None:
    languages = [language for language in HIGH + LOW_MID if language in scores]
    if not languages:
        print("Warning: no language scores to plot")
        return
    labels = [ISO3[language] for language in languages]
    values = [float(np.mean(scores[language]["overall"])) for language in languages]
    fig = plot_radar(labels, values, title="Overall score by language")
    output_path = OUTPUT_DIR / "traj_scores_by_language_overall.pdf"
    fig.savefig(output_path)
    print(f"Wrote {output_path}")


def plot_radar(labels: list[str], values: list[float], title: str) -> plt.Figure:
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    closed_values = values + values[:1]

    fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={"projection": "polar"})
    ax.plot(closed_angles, closed_values, color=BLUE, linewidth=2)
    ax.fill(closed_angles, closed_values, color=BLUE, alpha=0.2)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    ax.set_ylim(1, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_title(title, pad=20)
    return fig


if __name__ == "__main__":
    main()
