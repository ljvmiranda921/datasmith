import argparse
import asyncio
import json
import logging
import sys
import hashlib

import litellm
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
litellm.suppress_debug_info = True

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO,
)
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Score agent research trajectories with an LLM judge")
    parser.add_argument("--input_dataset", type=str, required=True, help="HuggingFace dataset of the repository containing agent traces.")
    # fmt: on
    ...
