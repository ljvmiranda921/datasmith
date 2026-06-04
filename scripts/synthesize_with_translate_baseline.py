import argparse
import logging
import random

import litellm
from dotenv import load_dotenv
from datasets import load_dataset
from tqdm import tqdm

load_dotenv()
litellm.suppress_debug_info = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Perform synthetic data generation using translate-test (translate from English to target language and answer in target).")
    parser.add_argument("-m", "--model", required=True, help="LiteLLM model string for the translation model.")
    parser.add_argument("-l", "--language", required=True, help="Target language for the conversation (e.g., German, French, Swahili, etc.)")
    parser.add_argument("-D", "--seed_dataset", required=True, help="HuggingFace dataset name to source the messages.")
    parser.add_argument("--message_column", default="message", type=str, help="Column name containing the messages in ChatML format.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    parser.add_argument("--shuffle", action="store_true", default=False, help="If set, will shuffle the prompt dataset before splitting.")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()


def load_seed_messages(
    dataset_name: str,
    *,
    split: str = "train",
    message_column: str = "message",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> list[dict]:
    ds = load_dataset(dataset_name, split=split)

    if limit is not None:
        if shuffle:
            ds = ds.shuffle(seed=seed)
        ds = ds.select(range(limit))
    return [
        {
            "message": row[message_column],
            "source": row["source"],
            "source_id": row["source_id"],
            "prompt": row["prompt"],
        }
        for row in ds
    ]


if __name__ == "__main__":
    main()
