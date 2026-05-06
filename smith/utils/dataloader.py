import json
import logging
import random

from datasets import load_dataset

log = logging.getLogger(__name__)


def load_seed_prompts(
    dataset_name: str,
    split: str,
    column: str,
    limit: int | None,
    shuffle: bool = False,
) -> list[dict]:
    """Load seed prompts from a HuggingFace dataset or a local JSONL file.

    Returns a list of dicts with key ``prompt``, plus ``source_id`` when the
    source dataset has that column.
    """
    if dataset_name.endswith(".jsonl"):
        with open(dataset_name) as f:
            rows = [json.loads(line) for line in f]
        prompts = [
            {"prompt": r[column], **({"source_id": r["source_id"]} if "source_id" in r else {})}
            for r in rows
        ]
    else:
        ds = load_dataset(dataset_name, split=split)
        has_source_id = "source_id" in ds.column_names
        prompts = [
            {"prompt": r[column], **({"source_id": r["source_id"]} if has_source_id else {})}
            for r in ds
        ]

    if shuffle:
        log.info("Shuffling prompt dataset before splitting")
        random.shuffle(prompts)

    if limit is not None:
        prompts = prompts[:limit]
    return prompts
