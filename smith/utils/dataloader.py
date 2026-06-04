import json
import logging
import random
from pathlib import Path

from datasets import Dataset, load_dataset

log = logging.getLogger(__name__)


def load_seed_dataset(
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
            {
                "prompt": r[column],
                **({"source_id": r["source_id"]} if "source_id" in r else {}),
            }
            for r in rows
        ]
    else:
        ds = load_dataset(dataset_name, split=split)
        has_source_id = "source_id" in ds.column_names
        prompts = [
            {
                "prompt": r[column],
                **({"source_id": r["source_id"]} if has_source_id else {}),
            }
            for r in ds
        ]

    if shuffle:
        log.info("Shuffling prompt dataset before splitting")
        random.shuffle(prompts)

    if limit is not None:
        prompts = prompts[:limit]
    return prompts


def push_jsonl_to_hub(
    jsonl_path: Path,
    repo_id: str,
    config_name: str = "default",
    append: bool = False,
) -> None:
    """Push a local JSONL file to a HuggingFace Hub repo as a single config.

    When ``append`` is True, the function tries to load the existing config
    from ``repo_id`` and merges it with the new rows, deduplicating by ``id``
    (newer rows replace older ones with the same id). When the config does
    not yet exist on the Hub, the new rows are pushed as-is.
    """
    new_ds = load_dataset("json", data_files=str(jsonl_path), split="train")

    if append:
        try:
            existing = load_dataset(repo_id, config_name, split="train")
            log.info(f"Loaded {len(existing)} existing rows from {repo_id} (config={config_name})")  # fmt: skip
        except Exception as e:
            log.info(f"No existing rows at {repo_id} (config={config_name}) — pushing fresh ({type(e).__name__}: {e})")  # fmt: skip
            existing = None

        if existing is not None:
            records: dict[str, dict] = {}
            for row in existing:
                records[row["id"]] = row
            for row in new_ds:
                records[row["id"]] = row
            log.info(f"Merged {len(existing)} existing + {len(new_ds)} new -> {len(records)} unique rows")  # fmt: skip
            new_ds = Dataset.from_list(
                list(records.values()), features=existing.features
            )

    new_ds.push_to_hub(repo_id, config_name=config_name)
    log.info(f"Pushed to https://huggingface.co/datasets/{repo_id} (config={config_name})")  # fmt: skip
