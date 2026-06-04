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
    # fmt: on


def main():
    pass


if __name__ == "__main__":
    main()
