import argparse
import asyncio
import json
import logging
from pathlib import Path

from datasets import load_dataset

import litellm

from smite.agent import Agent
from smite.prompts import USER_SYSTEM_PROMPT, ASSISTANT_SYSTEM_PROMPT
from smite.tools import TOOLS, execute_tool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Run SMITE Framework")
    # fmt: off
    parser.add_argument("-m", "--model", required=True, help="LitelLM model string")
    parser.add_argument("--language", required=True, help="Target language for the conversation (e.g., German, French, Swahili, etc.)")
    parser.add_argument("--prompt_dataset", required=True, help="HuggingFace dataset name to source the prompts.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--prompt_column", default="prompt", help="Column name containing the seed prompts.")
    parser.add_argument("-l", "--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--max_turns", type=int, default=10, help="Maximum number of back and forth turns per conversation.")
    parser.add_argument("-R", "--reasoning", action="store_true", help="Set thinking or reasoning on.")
    parser.add_argument("--max-concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("-o", "--output_path", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    # fmt: on
    return parser.parse_args()
