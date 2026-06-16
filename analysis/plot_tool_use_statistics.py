import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from datasets import load_dataset

from analysis.utils import PLOT_CONFIG

plt.rcParams.update(PLOT_CONFIG)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Plot tool calls per language.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")  # fmt: skip
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_by_language.pdf"))  # fmt: skip
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick test runs.")  # fmt: skip
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()


if __name__ == "__main__":
    main()
