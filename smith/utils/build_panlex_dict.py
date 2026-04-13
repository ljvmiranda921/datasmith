import argparse
import json
import time
from pathlib import Path

import polars as pl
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
        build(args.source, target, args.output_dir / f"{args.source}-{target}.json")


def build(source: str, target: str, output: Path):
    lock = output.with_suffix(".building")
    t0 = time.perf_counter()
    try:
        ds_src = load_dataset("cointegrated/panlex-meanings", name=source, split="train")  # fmt: skip
        ds_tgt = load_dataset("cointegrated/panlex-meanings", name=target, split="train")  # fmt: skip

        df_src = ds_src.to_polars().select(["meaning", "txt"]).rename({"txt": "txt_src"})  # fmt: skip
        df_tgt = ds_tgt.to_polars().select(["meaning", "txt"]).rename({"txt": "txt_tgt"}) # fmt: skip

        result = (
            df_src.join(df_tgt, on="meaning")
            .unique(subset=["txt_src", "txt_tgt"])
            .with_columns(pl.col("txt_src").str.to_lowercase())
            .group_by("txt_src")
            .agg(pl.col("txt_tgt").sort())
            .to_dict(as_series=False)
        )

        dictionary = dict(zip(result["txt_src"], result["txt_tgt"]))
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(dictionary, f, ensure_ascii=False, indent=0)

        elapsed = time.perf_counter() - t0
        size_kb = output.stat().st_size / 1024
        print(
            f"Built {source} to {target}: {len(dictionary)} entries to {output} ({elapsed:.1f}, {size_kb:.1f} KB)"
        )

    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
