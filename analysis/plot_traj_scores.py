import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset

from analysis.utils import BLUE, HIGH, ISO3, LOW_MID, PLOT_CONFIG

plt.rcParams.update(PLOT_CONFIG)

CRITERIA = ["evidence_groundedness", "information_density", "research_efficiency"]
OUTPUT_DIR = Path("analysis/outputs")


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Radar chart for the languages")
    parser.add_argument("--repo_id_prefix", type=str, default="ljvmiranda921/gsd-judgelm-traj-", help="Prefix to download datasets from per language.")
    parser.add_argument("--plot_by_resource", action="store_true", help="Creates two spider charts for each resource level.")
    parser.add_argument("--plot_by_language_overall", action="store_true", help="The radar charts are for each language, and only plots the overall score.")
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


def load_scores(repo_id_prefix: str, limit: int | None) -> dict[str, dict]:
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
        per_criterion = {c: float(np.mean([row["scores"][c]["score"] for row in rows])) for c in CRITERIA}  # fmt: skip
        overall = float(np.mean([row["overall"] for row in rows if row.get("overall") is not None]))  # fmt: skip
        scores[language] = {"per_criterion": per_criterion, "overall": overall}
        print(f"Loaded {language}: {len(rows)} scored rows, overall {overall:.2f}")
    return scores


def plot_by_resource(scores: dict[str, dict]) -> None:
    labels = [c.replace("_", " ").title() for c in CRITERIA]
    for name, languages in (("High", HIGH), ("Low-Mid", LOW_MID)):
        present = [language for language in languages if language in scores]
        if not present:
            print(f"Warning: no data for {name}-resource languages, skipping")
            continue
        values = [float(np.mean([scores[language]["per_criterion"][c] for language in present])) for c in CRITERIA]  # fmt: skip
        fig = plot_radar(labels, values, title=f"{name}-resource")
        output_path = OUTPUT_DIR / f"traj_scores_{name.lower().replace('-', '_')}.pdf"
        fig.savefig(output_path)
        print(f"Wrote {output_path}")


def plot_by_language_overall(scores: dict[str, dict]) -> None:
    languages = [language for language in HIGH + LOW_MID if language in scores]
    if not languages:
        print("Warning: no language scores to plot")
        return
    labels = [ISO3[language] for language in languages]
    values = [scores[language]["overall"] for language in languages]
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
