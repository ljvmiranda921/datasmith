import argparse
import logging


import gradio as gr
from datasets import Dataset, load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Annotation UI for scoring agent trajectories.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input_dataset", required=True, help="HuggingFace dataset IDwith agent trace fields.")
    parser.add_argument("--split", default="train", help="HuggingFace ID split.")
    parser.add_argument("--limit", type=int, default=None, help="Annotate at most N rows")
    parser.add_argument("--trajectory_column", default="agent_trace", help="Record field holding list of trajectory steps.")
    # fmt: on


def main():
    pass


if __name__ == "__main__":
    main()
