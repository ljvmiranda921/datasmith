import os
import argparse
import logging


import gradio as gr
from datasets import Dataset, load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Annotation UI for scoring agent trajectories.")
    subparser = parser.add_subparsers(dest="command", required=True)

    annotate = subparser.add_parser("annotate", help="Launch the Gradio annotation UI.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--input_dataset", required=True, help="HuggingFace dataset IDwith agent trace fields.")
    parser.add_argument("--split", default="train", help="HuggingFace ID split.")
    parser.add_argument("--limit", type=int, default=None, help="Annotate at most N rows")
    parser.add_argument("--trajectory_column", default="agent_trace", help="Record field holding list of trajectory steps.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying --limit.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --shuffle. Default: 42.")
    parser.add_argument("--annotator", default=os.environ.get("USER", ""), help="Recorded in each row. Default: $USER.")
    parser.add_argument("--hf_output_repo_id", default=None, help="If set, push --output to this repo after each save.")
    parser.add_argument("--port", type=int, default=7860, help="Port for the Gradio server. Default: 7860.")
    parser.add_argument("--save_every", type=int, default=16, help="Upload to --hf_output_repo_id after every N items.")
    # fmt: on
    return parser.parse_args()


def main():
    pass


if __name__ == "__main__":
    main()
