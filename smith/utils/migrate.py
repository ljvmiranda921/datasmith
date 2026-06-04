import argparse
import glob
import logging
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

FIELD = "research_early_stopping"
CONFIG = "default"
SPLIT = "train"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", nargs="+", help="HF repo IDs to backfill.")
    args = parser.parse_args()

    for repo_id in args.repos:
        try:
            backfill_one(repo_id)
        except Exception as e:
            log.error(f"Failed on {repo_id}: {type(e).__name__}: {e}")


def backfill_one(repo_id: str) -> None:
    log.info(f"Snapshotting parquet files from {repo_id}")
    local_dir = snapshot_download(
        repo_id, repo_type="dataset", allow_patterns="data/*.parquet"
    )
    parquet_files = sorted(glob.glob(str(Path(local_dir) / "data" / "*.parquet")))
    if not parquet_files:
        log.error(f"\tNo parquet files found under data/ in {repo_id}; skipping")
        return
    log.info(f"\tFound {len(parquet_files)} parquet file(s)")

    ds = load_dataset("parquet", data_files=parquet_files, split=SPLIT)
    n = len(ds)
    log.info(f"\t{n} rows")

    if FIELD not in ds.column_names:
        log.info(f"\tAdding '{FIELD}'=False to all rows")
        ds = ds.add_column(FIELD, [False] * n)
    else:
        nulls = sum(1 for v in ds[FIELD] if v is None)
        if nulls:
            log.info(f"\tCoercing {nulls} null '{FIELD}' values to False")
            ds = ds.map(lambda r: {**r, FIELD: False if r[FIELD] is None else r[FIELD]})
        else:
            log.info(
                f"\tField '{FIELD}' present with no nulls — re-pushing anyway to refresh README schema"
            )

    api = HfApi()
    try:
        api.delete_file(
            "README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="reset stale README before backfill push",
        )
        log.info("\tDeleted stale README.md")
    except Exception as e:
        log.info(f"\tREADME.md delete skipped ({type(e).__name__}: {e})")

    log.info(f"\tPushing to {repo_id} (config={CONFIG})")
    ds.push_to_hub(repo_id, config_name=CONFIG)
    log.info(f"\tDone: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
