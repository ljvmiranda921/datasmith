import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import litellm
from dotenv import load_dotenv
from datasets import load_dataset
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
    parser.add_argument("-i", "--input_dataset", type=str, required=True, help="HuggingFace dataset of the repository containing agent traces.")
    parser.add_argument("-o", "--output_path", default="data/teacher.jsonl", help="Output JSONL path.")
    parser.add_argument("-m", "--model", type=str, required=True, help="LiteLLM model string for the judge.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name').")
    parser.add_argument("--append", action="store_true", help="When --output is a HuggingFace dataset, merge with existing rows and dedupe by id (newer wins).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for the judge (0 for determinism).")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N records (dry run).")
    parser.add_argument("--max_concurrency", type=int, default=8, help="Maximum number of concurrent judge calls.")
    parser.add_argument("--trajectory_column", type=str, default="agent_trace", help="Record field holding the list of trajectory steps.")
    parser.add_argument("--id_column", type=str, default="id", help="The ID field containing the unique ID from the input dataset. The output LM judgments will have the same field.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    trajectories = load_dataset(args.input_dataset, split="train")
    if args.limit is not None:
        trajectories = trajectories.select(range(args.limit))

    records = [
        {
            args.id_column: row[args.id_column],
            "seed_prompt": row["seed_prompt"],
            "language": row["language"],
            args.trajectory_column: row[args.trajectory_column],
        }
        for row in trajectories
    ]
    results = asyncio.run(
        llm_judge_batch(
            records,
            model=args.model,
            max_concurrency=args.max_concurrency,
            temperature=args.temperature,
        )
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
