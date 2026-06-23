import os
import random
import argparse
import logging
from pathlib import Path


import gradio as gr
import srsly
from datasets import Dataset, load_dataset
from smith.utils.dataloader import push_jsonl_to_hub

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Annotation UI for scoring agent trajectories.")
    subparser = parser.add_subparsers(dest="command", required=True)

    annotate_parser = subparser.add_parser("annotate", help="Launch the Gradio annotation UI.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    annotate_parser.add_argument("--input_dataset", required=True, help="HuggingFace dataset IDwith agent trace fields.")
    annotate_parser.add_argument("--split", default="train", help="HuggingFace ID split.")
    annotate_parser.add_argument("--limit", type=int, default=None, help="Annotate at most N rows")
    annotate_parser.add_argument("--trajectory_column", default="agent_trace", help="Record field holding list of trajectory steps.")
    annotate_parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying --limit.")
    annotate_parser.add_argument("--seed", type=int, default=42, help="Seed for --shuffle. Default: 42.")
    annotate_parser.add_argument("--annotator", default=os.environ.get("USER", ""), help="Recorded in each row. Default: $USER.")
    annotate_parser.add_argument("--output", default="data/reference_trajectories.jsonl", help="Local JSONL the annotations are written to.")
    annotate_parser.add_argument("--hf_output_repo_id", default=None, help="If set, push --output to this repo after each save.")
    annotate_parser.add_argument("--save_every", type=int, default=16, help="Upload to --hf_output_repo_id after every N items.")
    annotate_parser.add_argument("--port", type=int, default=7860, help="Port for the Gradio server. Default: 7860.")

    upload_parser = subparser.add_parser("upload", help="Push an annotation JSONL to the HuggingFace Hub.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    upload_parser.add_argument("jsonl_path", help="Local annotation JSONL to upload.")
    upload_parser.add_argument("--hf_output_repo_id", required=True, help="Target HuggingFace dataset repo id.")
    upload_parser.add_argument("--append", action="store_true", help="Merge with existing rows and dedupe by id (newer wins).")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    if args.command == "upload":
        push_jsonl_to_hub(
            Path(args.jsonl_path),
            args.hf_output_repo_id,
            config_name="default",
            append=args.append,
        )

    app = build_app()


def build_app(
    dataset: str,
    *,
    shuffle: bool,
    annotator: str,
    hf_output_repo_id: str | None,
    save_every: int = 16,
    output: str = "data/reference_trajectories.jsonl",
    split: str = "train",
    limit: int | None = None,
    trajectory_column: str = "agent_trace",
    seed: int = 42,
) -> gr.Blocks:
    records = list(load_dataset(dataset, split=split))
    if shuffle:
        random.Random(seed).shuffle(records)
    if limit is not None:
        records = records[:limit]

    done_ids = get_annotated_ids(output, hf_output_repo_id)
    todo_ids = [record for record in records if str(record.get("id")) not in done_ids]
    log.info(f"Loaded {len(records)} rows; {len(todo_ids)} left to annotate ({len(records) - len(todo_ids)} already done)")  # fmt: skip

    with gr.Blocks(
        title="Score trajectories",
        theme=gr.themes.Soft(primary_hue="teal"),
    ) as app:
        gr.Markdown(f"## Score trajectories: {dataset}")
        pos_state = gr.State(0)
        saved_state = gr.State(0)

        with gr.Row():
            with gr.Column(scale=3):
                header = gr.Markdown()
                trace_chat = gr.Chatbot(type="messages", label="Research Trace", height=620)  # fmt: skip

            with gr.Column(scale=2):
                with gr.Accordion("Final conversation", open=True):
                    pass


def get_annotated_ids(
    output_path: str,
    hf_output_repo_id: str | None = None,
) -> set[str]:
    """Get IDs that are already done annotation"""
    ids = set()
    if Path(output_path).exists():
        ids.update(str(record.get("id")) for record in srsly.read_jsonl(output_path))
    if hf_output_repo_id:
        try:
            ids.update(str(record["id"]) for record in load_dataset(hf_output_repo_id, split="train"))  # fmt: skip
        except Exception as e:
            log.info(f"No existing annotations at {hf_output_repo_id} ({type(e).__name__})")  # fmt: skip
    return ids


if __name__ == "__main__":
    main()
