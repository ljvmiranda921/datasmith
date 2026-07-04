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
    return_full_messages: bool = False,
    config: str | None = None,
) -> list[dict]:
    """Load seed prompts from a HuggingFace dataset or a local JSONL file.

    By default returns dicts with key ``prompt`` (read from ``column``), plus
    ``source_id`` when present. When ``return_full_messages`` is True, ``column``
    is the conversation column instead: each dict carries ``message``
    (list[{role, content}]) along with ``source`` and ``source_id``. ``config``
    selects a named config (subset) of the Hub dataset, e.g. a per-language
    config; it is ignored for local JSONL files.
    """
    if dataset_name.endswith(".jsonl"):
        with open(dataset_name) as f:
            rows = [json.loads(line) for line in f]
    else:
        rows = load_dataset(dataset_name, name=config, split=split)

    def _row(r):
        if return_full_messages:
            return {
                "message": r[column],
                "source": r["source"],
                "source_id": r["source_id"],
            }
        entry = {"prompt": r[column]}
        if "source_id" in r:
            entry["source_id"] = r["source_id"]
        return entry

    examples = [_row(r) for r in rows]

    if shuffle:
        log.info("Shuffling prompt dataset before splitting")
        random.shuffle(examples)

    if limit is not None:
        examples = examples[:limit]
    return examples


def load_jsonl(jsonl_path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, one per line."""
    with open(jsonl_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records: list[dict], jsonl_path: str | Path) -> None:
    """Write a list of dicts to a JSONL file, one record per line."""
    Path(jsonl_path).parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    log.info(f"Wrote {len(records)} records to {jsonl_path}")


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


def is_valid_conversation(messages: list[dict]) -> bool:
    """True if the dialogue strictly alternates user/assistant: starts with user,
    ends with assistant, and every turn has non-empty content."""
    if not messages:
        return False
    for i, m in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if m["role"] != expected or not m["content"].strip():
            return False
    return messages[-1]["role"] == "assistant"
