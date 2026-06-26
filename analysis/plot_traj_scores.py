import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.colors import LinearSegmentedColormap

from analysis.utils import BLUE, DARK, HIGH, ISO3, LOW_MID, PLOT_CONFIG, SMALL

plt.rcParams.update(PLOT_CONFIG)

CRITERIA = ["evidence_groundedness", "information_density", "research_efficiency"]
OUTPUT_DIR = Path("analysis/outputs")


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Heatmap of judge scores per language and criterion.")
    parser.add_argument("--repo_id_prefix", type=str, default="ljvmiranda921/gsd-judgelm-traj-", help="Prefix to download datasets from per language.")
    parser.add_argument("--limit", type=int, help="Number of instances per language to average over.")
    parser.add_argument("--figsize", type=float, nargs=2, default=[4.0, 4.6], metavar=("W", "H"), help="Figure size in inches.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores(args.repo_id_prefix, args.limit)
    plot_heatmap(scores, args.figsize)


def load_scores(repo_id_prefix: str, limit: int | None) -> dict[str, dict[str, float]]:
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
        scores[language] = {c: float(np.mean([row["scores"][c]["score"] for row in rows])) for c in CRITERIA}  # fmt: skip
        print(f"Loaded {language}: {len(rows)} scored rows")
    return scores


def plot_heatmap(scores: dict[str, dict[str, float]], figsize: tuple[float, float]) -> None:  # fmt: skip
    languages = [language for language in HIGH + LOW_MID if language in scores]
    if not languages:
        print("Warning: no language scores to plot")
        return
    col_labels = [c.replace("_", "\n").title() for c in CRITERIA]
    matrix = np.array(
        [[scores[language][c] for c in CRITERIA] for language in languages]
    )

    fig, ax = plt.subplots(figsize=figsize)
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
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)  # fmt: skip
    ax.set_yticks(range(len(languages)))
    ax.set_yticklabels([ISO3[language] for language in languages])
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.7, pad=0.06, label="LLM-as-a-judge score\n(avg. of 1k examples)")  # fmt: skip

    output_path = OUTPUT_DIR / "traj_scores_heatmap.pdf"
    fig.savefig(output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
