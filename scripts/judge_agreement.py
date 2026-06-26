import argparse

import numpy as np
import srsly
from datasets import load_dataset

CRITERIA = ["evidence_groundedness", "information_density", "research_efficiency"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Judge-vs-human agreement on the gold set.")
    parser.add_argument("--gold_repo_id", type=str, default="ljvmiranda921/gsd-gold-traj", help="HuggingFace dataset with human gold scores.")
    parser.add_argument("--judge_output", type=str, default="data/judge_on_gold.jsonl", help="JSONL of judge scores on the same trajectories.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    human = {row["id"]: row["scores"] for row in load_dataset(args.gold_repo_id, split="train") if row.get("scores")}  # fmt: skip
    judge = {row["id"]: row["scores"] for row in srsly.read_jsonl(args.judge_output) if row.get("scores")}  # fmt: skip
    ids = [i for i in human if i in judge]
    print(f"{len(ids)} paired items")
    for criterion in CRITERIA:
        h = [human[i][criterion]["score"] for i in ids]
        j = [judge[i][criterion]["score"] for i in ids]
        exact = np.mean([x == y for x, y in zip(h, j)])
        within_one = np.mean([abs(x - y) <= 1 for x, y in zip(h, j)])
        correlation = np.corrcoef(h, j)[0, 1]
        print(f"{criterion:30s} QWK={quadratic_weighted_kappa(h, j):.2f}  exact={exact:.0%}  ±1={within_one:.0%}  r={correlation:.2f}")  # fmt: skip


def quadratic_weighted_kappa(human: list[int], judge: list[int], lo: int = 1, hi: int = 5) -> float:
    size = hi - lo + 1
    observed = np.zeros((size, size))
    for x, y in zip(human, judge):
        observed[x - lo, y - lo] += 1
    weights = np.array([[((i - j) ** 2) / ((size - 1) ** 2) for j in range(size)] for i in range(size)])  # fmt: skip
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    return 1 - (weights * observed).sum() / (weights * expected).sum()


if __name__ == "__main__":
    main()
