import argparse
import datetime
import json
import logging
import os
import random
from pathlib import Path

import gradio as gr
import srsly
from datasets import load_dataset

from smith.utils.dataloader import push_jsonl_to_hub

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

RUBRIC: dict[str, str] = {
    "evidence_groundedness": (
        "Whether the factual claims, cultural references, and content of the synthesized "
        "dialogue are supported by information the agent actually retrieved through tools, "
        "rather than asserted from the model's priors. High = the dialogue's substantive "
        "content traces back to tool outputs, and when the agent lacked a fact it searched "
        "instead of guessing; low = key claims are unsupported, fabricated, or contradicted "
        "by the retrieved evidence."
    ),
    "research_density": (
        "The proportion of the agent's retrieved information that is relevant and useful for "
        "producing the sample. High = retrievals are on-target and directly inform the "
        "synthesis; low = noisy, off-topic, or padded with weakly relevant results that do "
        "not contribute."
    ),
    "non_redundancy_efficiency": (
        "How efficiently the trajectory uses its tool calls. High = each query adds new "
        "information and research progresses without repetition; low = duplicate or "
        "near-duplicate queries and wheel-spinning that do not advance the synthesis."
    ),
    "cultural_linguistic_localization": (
        "Whether the research trajectory led to a synthesized dialogue that is authentic to "
        "the target language and culture. High = natural, correct target-language usage with "
        "culturally apt references localized to native speakers, backed by linguistic and "
        "cultural tool use; low = translationese, generic or Western-default framing, or "
        "language errors that betray ungrounded generation."
    ),
}

DIMENSIONS = tuple(RUBRIC.keys())
SCALE = {1: "very poor", 2: "poor", 3: "adequate", 4: "good", 5: "excellent"}

FORCE_LIGHT_THEME_JS = """
() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.replace(url.href);
    }
}
"""

ANNOTATION_CSS = """
:root { --chiablue: #254eff; --chiacream: #f8ecda; }
* { font-family: Arial, sans-serif !important; }
"""


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Annotation UI for scoring agent trajectories.")
    subparser = parser.add_subparsers(dest="command", required=True)

    annotate_parser = subparser.add_parser("annotate", help="Launch the Gradio annotation UI.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    annotate_parser.add_argument("--input_dataset", required=True, help="HuggingFace dataset ID with agent trace fields.")
    annotate_parser.add_argument("--split", default="train", help="HuggingFace ID split.")
    annotate_parser.add_argument("--limit", type=int, default=None, help="Annotate at most N rows.")
    annotate_parser.add_argument("--trajectory_column", default="agent_trace", help="Record field holding list of trajectory steps.")
    annotate_parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before applying --limit.")
    annotate_parser.add_argument("--anonymize", action="store_true", help="Remove any trace of source data (useful for creating anonymous versions for submission).")
    annotate_parser.add_argument("--seed", type=int, default=42, help="Seed for --shuffle. Default: 42.")
    annotate_parser.add_argument("--annotator", default=os.environ.get("USER", ""), help="Recorded in each row. Default: $USER.")
    annotate_parser.add_argument("--output", default="data/reference_trajectories.jsonl", help="Local JSONL the annotations are written to.")
    annotate_parser.add_argument("--hf_output_repo_id", default=None, help="HuggingFace repo ID to store the outputs.")
    annotate_parser.add_argument("--save_every", type=int, default=16, help="Upload to --hf_output_repo_id after every N saves.")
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
        return

    app = build_app(
        dataset=args.input_dataset,
        split=args.split,
        limit=args.limit,
        trajectory_column=args.trajectory_column,
        output=args.output,
        shuffle=args.shuffle,
        seed=args.seed,
        annotator=args.annotator,
        hf_output_repo_id=args.hf_output_repo_id,
        save_every=args.save_every,
        anonymize=args.anonymize,
    )
    app.launch(server_port=args.port, theme="allenai/gradio-theme", js=FORCE_LIGHT_THEME_JS, css=ANNOTATION_CSS)  # fmt: skip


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
    anonymize: bool = False,
) -> gr.Blocks:
    records = list(load_dataset(dataset, split=split))
    if shuffle:
        random.Random(seed).shuffle(records)
    if limit is not None:
        records = records[:limit]

    done_ids = get_annotated_ids(output, hf_output_repo_id)
    todo_records = [record for record in records if str(record.get("id")) not in done_ids]  # fmt: skip
    log.info(f"Loaded {len(records)} rows; {len(todo_records)} left to annotate ({len(records) - len(todo_records)} already done)")  # fmt: skip

    with gr.Blocks(
        title="Score DataSmith Trajectories", analytics_enabled=False
    ) as app:
        intro = "## Score the quality of DataSmith Trajectories\n\nRead the Research Phase (the agent's thinking and tool calls) and the Generation Phase (the resulting dialogue), then score every dimension below and click Save & next."  # fmt: skip
        if not anonymize:
            intro += f"\n\nSource: `{dataset}`"
        gr.Markdown(intro)
        pos_state = gr.State(0)
        saved_state = gr.State(0)
        header = gr.Markdown(height=160, container=True)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Research Phase")
                trace_chat = gr.Chatbot(show_label=False, height=520, group_consecutive_messages=False)  # fmt: skip
            with gr.Column():
                gr.Markdown("### Generation Phase")
                convo_chat = gr.Chatbot(show_label=False, height=520)

        with gr.Group(elem_classes=["annotation-panel"]):
            progress = gr.Markdown()
            score_radios = []
            justification_boxes = []
            for dimension in DIMENSIONS:
                with gr.Group(elem_classes=["criterion"]):
                    gr.Markdown(f"### {dimension.replace('_', ' ').title()}\n\n*{RUBRIC[dimension]}*")  # fmt: skip
                    score_radios.append(gr.Radio(choices=[1, 2, 3, 4, 5], label="Score", info=f"1 = {SCALE[1]} … 5 = {SCALE[5]}"))  # fmt: skip
                    justification_boxes.append(gr.Textbox(label="Justification (optional)", lines=2))  # fmt: skip
            label_radio = gr.Radio(choices=["good", "middle", "bad"], label="Overall label (optional)")  # fmt: skip
            notes_box = gr.Textbox(label="Notes (optional)", lines=2)
            with gr.Row():
                back_button = gr.Button("<- Back")
                skip_button = gr.Button("Skip ->")
                save_button = gr.Button("Save & next", variant="primary")

        def _show(pos: int, saved: int) -> tuple:
            if pos < len(todo_records):
                record = todo_records[pos]
                if anonymize:
                    meta = record.get("language", "")
                else:
                    meta = " · ".join(filter(None, [f"`{str(record.get('id', ''))[:12]}`", record.get("language", ""), record.get("model", "")]))  # fmt: skip
                header_md = f"{meta}\n\n**Seed:** {record.get('seed_prompt', '')}"
                trace_messages = build_trace_messages(record.get(trajectory_column))
                convo = record.get("messages") or []
            else:
                header_md, trace_messages, convo = "### All done\nNo more un-scored items in this slice.", [], []  # fmt: skip
            shown = min(pos + 1, len(todo_records)) if todo_records else 0
            progress_md = f"**{len(records) - len(todo_records) + saved} / {len(records)}** annotated · item **{shown}** of **{len(todo_records)}** this session"  # fmt: skip
            resets = (
                [gr.update(value=None) for _ in DIMENSIONS]
                + [gr.update(value="") for _ in DIMENSIONS]
                + [gr.update(value=None), gr.update(value="")]
            )
            return (pos, saved, header_md, trace_messages, convo, progress_md, *resets)

        def _save_and_next(pos: int, saved: int, *values):
            if pos >= len(todo_records):
                return _show(pos, saved)
            count = len(DIMENSIONS)
            scores, justifications = values[:count], values[count : 2 * count]
            label, notes = values[2 * count], values[2 * count + 1]
            if any(score is None for score in scores):
                gr.Warning("Score every dimension before saving.")
                return (pos, saved, *(gr.update() for _ in outputs[2:]))
            record = build_record(todo_records[pos], scores, justifications, label, notes, annotator, trajectory_column, dataset)  # fmt: skip
            save_annotation(output, record)
            saved += 1
            if hf_output_repo_id and save_every and saved % save_every == 0:
                try:
                    push_jsonl_to_hub(Path(output), hf_output_repo_id, config_name="default", append=True)  # fmt: skip
                except Exception as e:
                    log.warning(f"Hub push failed ({type(e).__name__}: {e}); annotations are safe locally")  # fmt: skip
            return _show(pos + 1, saved)

        score_widgets = [*score_radios, *justification_boxes, label_radio, notes_box]
        outputs = [pos_state, saved_state, header, trace_chat, convo_chat, progress, *score_widgets]  # fmt: skip
        app.load(_show, inputs=[pos_state, saved_state], outputs=outputs)
        save_button.click(_save_and_next, inputs=[pos_state, saved_state, *score_widgets], outputs=outputs)  # fmt: skip
        skip_button.click(lambda pos, saved: _show(min(pos + 1, len(todo_records)), saved), inputs=[pos_state, saved_state], outputs=outputs)  # fmt: skip
        back_button.click(lambda pos, saved: _show(max(pos - 1, 0), saved), inputs=[pos_state, saved_state], outputs=outputs)  # fmt: skip

    return app


def get_annotated_ids(
    output_path: str, hf_output_repo_id: str | None = None
) -> set[str]:
    ids = set()
    if Path(output_path).exists():
        ids.update(str(record.get("id")) for record in srsly.read_jsonl(output_path))
    if hf_output_repo_id:
        try:
            ids.update(str(record["id"]) for record in load_dataset(hf_output_repo_id, split="train"))  # fmt: skip
        except Exception as e:
            log.info(f"No existing annotations at {hf_output_repo_id} ({type(e).__name__})")  # fmt: skip
    return ids


def build_trace_messages(trace: list) -> list[dict]:
    messages = []
    for step in trace or []:
        kind = step.get("type", "")
        if kind == "tool_call":
            arguments = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in (step.get("arguments") or {}).items())  # fmt: skip
            messages.append({"role": "assistant", "content": f"`{step.get('name', '')}({arguments})`", "metadata": {"title": f"🔧 tool_call · {step.get('name', '')}"}})  # fmt: skip
        elif kind == "tool_result":
            messages.append({"role": "user", "content": step.get("content", ""), "metadata": {"title": f"📄 tool_result · {step.get('name', '')}"}})  # fmt: skip
        elif kind == "thinking":
            messages.append({"role": "assistant", "content": step.get("content", ""), "metadata": {"title": "🧠 thinking"}})  # fmt: skip
    return messages


def build_record(record: dict, scores, justifications, label, notes, annotator: str, trajectory_column: str, input_dataset: str) -> dict:  # fmt: skip
    return {
        "id": record.get("id"),
        "input_dataset": input_dataset,
        "seed_prompt": record.get("seed_prompt"),
        "language": record.get("language"),
        "model": record.get("model"),
        "agent_trace": record.get(trajectory_column),
        "messages": record.get("messages"),
        "scores": {
            dimension: {
                "score": int(scores[i]),
                "justification": justifications[i] or "",
            }
            for i, dimension in enumerate(DIMENSIONS)
        },
        "label": label or None,
        "notes": notes or "",
        "annotator": annotator,
        "annotated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def save_annotation(output_path: str, record: dict) -> None:
    existing = list(srsly.read_jsonl(output_path)) if Path(output_path).exists() else []
    existing = [row for row in existing if row.get("id") != record["id"]]
    existing.append(record)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    srsly.write_jsonl(output_path, existing)


if __name__ == "__main__":
    main()
