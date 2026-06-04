import argparse
import logging

import litellm
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
litellm.suppress_debug_info = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Perform synthetic data generation using translate-test (translate from English to target language and answer in target).")
    parser.add_argument("-m", "--model", required=True, help="LiteLLM model string for the translation model.")
    parser.add_argument("-D", "--seed_dataset", required=True, help="HuggingFace dataset name to source the messages.")
    parser.add_argument("--messages_column", default="messages", type=str, help="Column name containing the messages in ChatML format.")
    parser.add_argument("-l", "--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    # fmt: on


def main():
    pass


def load_seed_messages():
    pass


if __name__ == "__main__":
    main()
