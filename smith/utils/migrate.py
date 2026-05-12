import argparse
import logging

from datasets import load_dataset
from dotenv import load_dotenv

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
    log.info(f"Loading {repo_id} (config={CONFIG}, split={SPLIT})")
    ds = load_dataset(repo_id, CONFIG, split=SPLIT)
    n = len(ds)
    log.info(f"  {n} rows")

    if FIELD not in ds.column_names:
        log.info(f"  adding '{FIELD}'=False to all rows")
        ds = ds.add_column(FIELD, [False] * n)
    else:
        nulls = sum(1 for v in ds[FIELD] if v is None)
        if nulls:
            log.info(f"  coercing {nulls} null '{FIELD}' values to False")
            ds = ds.map(lambda r: {**r, FIELD: False if r[FIELD] is None else r[FIELD]})
        else:
            log.info(f"  '{FIELD}' already present with no nulls — nothing to do")
            return

    log.info(f"  pushing to {repo_id} (config={CONFIG})")
    ds.push_to_hub(repo_id, config_name=CONFIG)
    log.info(f"  done: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
