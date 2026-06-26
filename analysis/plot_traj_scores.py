import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.utils import PLOT_CONFIG

plt.rcParams.update(PLOT_CONFIG)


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

    if args.plot_by_resource:
        plot_by_resource()

    if args.plot_by_language_overall:
        plot_by_language_overall()


if __name__ == "__main__":
    main()
