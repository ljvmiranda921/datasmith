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
) -> list[str]:
    """Load seed prompts from a HuggingFace dataset or a local JSONL file."""
    if dataset_name.endswith(".jsonl"):
        with open(dataset_name) as f:
            prompts = [json.loads(line)[column] for line in f]
    else:
        ds = load_dataset(dataset_name, split=split)
        prompts = [row[column] for row in ds]

    if shuffle:
        log.info("Shuffling prompt dataset before splitting")
        random.shuffle(prompts)

    if limit is not None:
        prompts = prompts[:limit]
    return prompts
