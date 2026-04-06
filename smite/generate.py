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
    parser.add_argument("--model", required=True, help="LitelLM model string")
    parser.add_argument("--language", required=True, help="Target language for the conversation (e.g., German, French, Swahili, etc.)")
    parser.add_argument("--prompt_dataset", required=True, help="HuggingFace dataset name to source the prompts.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--prompt_column", default="prompt", help="Column name containing the seed prompts.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--max_turns", type=int, default=10, help="Maximum number of back and forth turns per conversation.")
    parser.add_argument("--reasoning", action="store_true", help="Set thinking or reasoning on.")
    parser.add_argument("--max-concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("--output", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    # fmt: on
