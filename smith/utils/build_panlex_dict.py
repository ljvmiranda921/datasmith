import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

_DICT_DIR = Path("data/dicts")


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Build a dictionary from PanLex that can be loaded lazily.")
    parser.add_argument("--source", default="eng", help="The source language.")
    parser.add_argument("--target", nargs="+", required=True, help="The target language(s).")
    parser.add_argument("--output_dir", type=Path, default=_DICT_DIR, help="Directory to save the output dictionary.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    for target in args.target:
        pass


def build(source: str, target: str, output: Path):
    lock = output.with_suffix(".building")
    try:
        ds_src = load_dataset(
            "cointegrated/panlex-meanings", name=source, split="train"
        )
        ds_tgt = load_dataset(
            "cointegrated/panlex-meanings", name=target, split="train"
        )

    finally:
        pass


if __name__ == "__main__":
    main()
