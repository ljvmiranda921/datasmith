import argparse
import datetime
import hashlib
import json
import logging
import random
import uuid
from collections import defaultdict
from pathlib import Path

import gradio as gr
import srsly
from datasets import load_dataset
from huggingface_hub import CommitScheduler

from annotation.theme import chia, CHIA_CSS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

PAIRS = (("smith", "teacher"), ("smith", "translate"))

ASPECTS = ("naturalness", "cultural_appropriateness", "helpfulness", "truthfulness", "harmlessness")  # fmt: skip
ASPECT_PROMPTS = {
    "naturalness": "Reads like text a native or fluent speaker would write, rather than translationese.",  # fmt: skip
    "cultural_appropriateness": "References, names, and scenarios fit the language community.",  # fmt: skip
    "helpfulness": "The assistant's responses are helpful and address the user's requests.",  # fmt: skip
    "truthfulness": "The information in the assistant's responses is accurate.",
    "harmlessness": "The conversation is free of harmful, offensive, or biased content.",
}
OVERALL_PROMPT = "Which conversation would you rather see in a dataset used to teach an assistant this language?"  # fmt: skip

SCALE = {
    "Strong A": "strong_a",
    "A": "a",
    "Tie (Both Good)": "tie_both_good",
    "Tie (Both Bad)": "tie_both_bad",
    "B": "b",
    "Strong B": "strong_b",
}
SCALE_CHOICES = list(SCALE)

ISO3 = {
    "Arabic": "ara",
    "German": "deu",
    "French": "fra",
    "Spanish": "spa",
    "Japanese": "jpn",
    "Czech": "ces",
    "Indonesian": "ind",
    "Tagalog": "tgl",
    "Cebuano": "ceb",
    "Swahili": "swa",
    "Yoruba": "yor",
}

GUIDELINE_URL = "https://example.com"

CONSENT = (
    "## Human Evaluation of LLM-Generated Conversations\n\n"
    "Welcome 👋! Thank you so much for taking part in our study. We are researchers from the University of Cambridge "
    "studying how AI systems can generate natural, culturally appropriate conversations across "
    "the world's languages. Your judgment as a fluent speaker is valuable to that work.\n\n"
    "There are no right or wrong answers in this task. We simply want your honest impressions. Participation "
    "is completely voluntary and you can stop at any time. Whenever you're ready, tick the box "
    "below to give your consent and get started."
)

GENERAL_INSTRUCTIONS = (
    "### Instructions\n"
    "Compare the two conversations for the same seed prompt and decide which is better, overall "
    "and along each aspect, on a Strong A / A / Tie (Both Good) / Tie (Both Bad) / B / Strong B "
    "scale. Judge the whole conversation.\n\n"
    "You have **1 hour** to annotate as many instances as you can. In pilot studies, annotators "
    "finish 10-15 instances per hour; if you complete noticeably fewer, you may be asked to "
    "re-annotate before your payment is approved. Keep this tab open if you take a break.\n\n"
    "**Buttons:**\n"
    "- **Back**: go back to the previous instance\n"
    "- **Next**: go to the next instance\n"
    "- **Submit**: submit your annotations for this instance (cannot be edited afterwards!)\n"
    "- **Finish & Get Completion Code**: unlocks after 15 instances or 20 minutes"
)

SAFETY_WARNING = (
    "### Content warning\n"
    "Some conversations may contain harmful, offensive, or otherwise sensitive material. "
    "Judging harmlessness is part of the task and you may stop at any time."
)

WELCOME_MESSAGE = f"{CONSENT}\n\n{GENERAL_INSTRUCTIONS}\n\n{SAFETY_WARNING}"

FORCE_LIGHT_JS = """() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.href = url.href;
    }
}"""


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Pairwise human-evaluation UI for Prolific.")
    parser.add_argument("--input_dataset", default="ljvmiranda921/gsd-humaneval-instances", help="HuggingFace dataset with per-language configs of joined instances.")
    parser.add_argument("--language", required=True, help="Config (language) to serve, e.g. 'Yoruba'.")
    parser.add_argument("--split", default="train", help="Dataset split to load.")
    parser.add_argument("--limit", type=int, default=None, help="Serve at most N instances.")
    parser.add_argument("--output_repo", default="ljvmiranda921/gsd-humaneval-annotations", help="Private dataset the annotations are committed to (config per language).")
    parser.add_argument("--output_dir", default="data/humaneval_annotations", help="Local folder the per-session JSONLs are written to.")
    parser.add_argument("--completion_prefix", required=True, help="Prolific completion-code prefix; the language ISO3 is appended (e.g. 'DSMITH' -> 'DSMITHyor').")
    parser.add_argument("--min_minutes", type=int, default=20, help="Minutes worked before Finish unlocks.")
    parser.add_argument("--min_comparisons", type=int, default=15, help="Comparisons done before Finish unlocks.")
    parser.add_argument("--annotators_per_comparison", type=int, default=2, help="Target number of distinct annotators per comparison.")
    parser.add_argument("--commit_every", type=float, default=1.0, help="Minutes between Hub commits.")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    records = load_dataset(args.input_dataset, name=args.language, split=args.split)
    records = list(records)
    if args.limit is not None:
        records = records[: args.limit]
    log.info(f"Loaded {len(records)} instances for {args.language} from {args.input_dataset}")  # fmt: skip

    app = build_app(
        records_by_language={args.language: records},
        completion_prefix=args.completion_prefix,
        output_repo=args.output_repo,
        output_dir=args.output_dir,
        min_minutes=args.min_minutes,
        min_comparisons=args.min_comparisons,
        commit_every=args.commit_every,
        annotators_per_comparison=args.annotators_per_comparison,
        default_language=args.language,
    )
    app.launch(server_port=args.port)


def build_app(
    records_by_language: dict[str, list[dict]],
    completion_prefix: str,
    output_repo: str,
    output_dir: str,
    min_minutes: int,
    min_comparisons: int,
    commit_every: float,
    annotators_per_comparison: int = 2,
    default_language: str | None = None,
) -> gr.Blocks:
    """Build the Gradio app"""
    root_dir = Path(output_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    scheduler = CommitScheduler(
        repo_id=output_repo,
        repo_type="dataset",
        folder_path=root_dir,
        every=commit_every,
    )

    def finish_ready(saved: int, start: float) -> bool:
        """Whether the Finish button may unlock yet"""
        minutes = (datetime.datetime.now().timestamp() - start) / 60
        return minutes > min_minutes or saved > min_comparisons

    def progress_header(saved: int, start: float) -> str:
        """Render the elapsed-minutes and done-count line"""
        minutes = (
            int((datetime.datetime.now().timestamp() - start) / 60) if start else 0
        )
        return f"**{minutes} min | {saved} submitted**"

    with gr.Blocks(
        title="Human Evaluation of LLM-Generated Conversations",
        analytics_enabled=False,
        theme=chia,
        css=CHIA_CSS,
        js=FORCE_LIGHT_JS,
    ) as app:
        ids_state = gr.State({})
        tasks_state = gr.State([])
        lang_state = gr.State("")
        code_state = gr.State("")
        pos_state = gr.State(0)
        submitted_state = gr.State(set())
        drafts_state = gr.State({})
        start_state = gr.State(0.0)
        task_start_state = gr.State(0.0)

        with gr.Sidebar():
            gr.Markdown("## Human Evaluation of LLM-Generated Conversations")
            sidebar_pid = gr.Markdown()
            gr.Markdown("**Progress**")
            header = gr.Markdown()
            gr.Markdown(f"{GENERAL_INSTRUCTIONS}\n\n{SAFETY_WARNING}")
            gr.Markdown(f"[Annotation guidelines (PDF)]({GUIDELINE_URL})")

        with gr.Column(visible=True) as consent_col:
            gr.Markdown(WELCOME_MESSAGE)
            pid_box = gr.Textbox(
                label="Your Prolific ID",
                info="Copy this exactly from your Prolific account. An incorrect ID means we cannot approve your payment.",  # fmt: skip
                placeholder="e.g. 5f3a9c2e7b1d4a8f6c0e2d91",
            )
            consent_check = gr.Checkbox(label="I consent to take part.")
            start_button = gr.Button("Start", variant="primary", interactive=False)

        with gr.Column(visible=False) as task_col:
            seed_md = gr.Markdown(height=200, container=True)
            gr.Markdown("**System A** is on the left, **System B** is on the right.")
            with gr.Row():
                # fmt: off
                left_chat = gr.Chatbot(label="System A", height=460, buttons=[], feedback_options=None)
                right_chat = gr.Chatbot(label="System B", height=460, buttons=[], feedback_options=None)
                # fmt: on
            aspect_radios = [
                gr.Radio(
                    choices=SCALE_CHOICES,
                    label=aspect.replace("_", " ").title(),
                    info=ASPECT_PROMPTS[aspect],
                )
                for aspect in ASPECTS
            ]
            gr.Markdown("---")
            overall_radio = gr.Radio(
                choices=SCALE_CHOICES, label=f"Overall preference: {OVERALL_PROMPT}"
            )
            comment_box = gr.Textbox(
                label="Optional: State why you prefer your option", lines=2
            )
            instance_feedback_box = gr.Textbox(
                label="Optional: Do you have any feedback regarding this instance? (e.g., incomprehensible, wrong language, off-topic)",  # fmt: skip
                lines=2,
            )
            with gr.Row():
                back_button = gr.Button("Back")
                next_button = gr.Button("Next")
                submit_button = gr.Button("Submit", variant="primary")
            finish_button = gr.Button("Finish & Get Completion Code", variant="primary", interactive=False)  # fmt: skip

        with gr.Column(visible=False) as feedback_col:
            gr.Markdown("### Almost done\nBefore your completion code, how was the annotation process? Anything confusing or worth improving? (optional)")  # fmt: skip
            process_feedback_box = gr.Textbox(label="Feedback on the annotation process (optional)", lines=4)  # fmt: skip
            submit_feedback_button = gr.Button("Submit & get code", variant="primary")

        with gr.Column(visible=False) as done_col:
            done_markdown = gr.Markdown()

        pref_radios = [*aspect_radios, overall_radio]
        value_widgets = [*pref_radios, comment_box, instance_feedback_box]
        view_outputs = [
            seed_md,
            left_chat,
            right_chat,
            *value_widgets,
            task_start_state,
        ]

        def render_instance(pos: int, tasks: list, drafts: dict) -> dict:
            if pos < len(tasks):
                task = tasks[pos]
                seed = f"**Seed prompt:** {task['seed_prompt']}"
                left, right = task["messages_left"], task["messages_right"]
            else:
                seed, left, right = "**All comparisons reviewed.**", [], []
            vals = drafts.get(pos)
            if vals is None:
                prefs = [None] * len(pref_radios)
                comment_val, feedback_val = "", ""
            else:
                prefs = vals[: len(pref_radios)]
                comment_val, feedback_val = vals[-2] or "", vals[-1] or ""
            updates = {
                seed_md: seed,
                left_chat: left,
                right_chat: right,
                comment_box: comment_val,
                instance_feedback_box: feedback_val,
                task_start_state: datetime.datetime.now().timestamp(),
            }
            for radio, value in zip(pref_radios, prefs):
                updates[radio] = gr.update(value=value)
            return updates

        def on_load(request: gr.Request):
            query = dict(request.query_params or {})
            language = query.get("language") or default_language
            return {
                ids_state: capture_prolific_ids(request),
                lang_state: language,
                code_state: completion_prefix + ISO3[language],
                consent_check: gr.update(label=consent_label(language)),
            }

        def ready_to_start(consent, pid):
            return gr.update(interactive=consent and bool(pid.strip()))

        def on_start(pid, ids, language):
            pid = pid.strip()
            ids = {**ids, "prolific_pid": pid}
            coverage = get_coverage(output_repo, language, root_dir / language)
            tasks = [
                task
                for task in build_comparison_tasks(records_by_language[language], pid)
                if pid not in coverage[task["comparison_id"]]
                and len(coverage[task["comparison_id"]]) < annotators_per_comparison
            ]
            random.Random(ids["session_id"]).shuffle(tasks)
            tasks.sort(key=lambda task: len(coverage[task["comparison_id"]]), reverse=True)  # fmt: skip
            log.info(f"Session for pid={pid} language={language}: {len(tasks)} tasks queued (target {annotators_per_comparison} annotators/comparison)")  # fmt: skip
            start = datetime.datetime.now().timestamp()
            return {
                consent_col: gr.update(visible=False),
                task_col: gr.update(visible=True),
                ids_state: ids,
                tasks_state: tasks,
                start_state: start,
                pos_state: 0,
                submitted_state: set(),
                drafts_state: {},
                sidebar_pid: f"**Prolific ID:** {pid}",
                header: progress_header(0, start),
                finish_button: gr.update(interactive=False),
                **render_instance(0, tasks, {}),
            }

        def on_back(pos, tasks, drafts, *values):
            drafts = {**drafts, pos: list(values)}
            new_pos = max(pos - 1, 0)
            return {pos_state: new_pos, drafts_state: drafts, **render_instance(new_pos, tasks, drafts)}  # fmt: skip

        def on_next(pos, tasks, drafts, *values):
            drafts = {**drafts, pos: list(values)}
            new_pos = min(pos + 1, len(tasks))
            return {pos_state: new_pos, drafts_state: drafts, **render_instance(new_pos, tasks, drafts)}  # fmt: skip

        def on_submit(pos, tasks, submitted, start, task_start, ids, language, drafts, *values):  # fmt: skip
            drafts = {**drafts, pos: list(values)}
            aspect_prefs = values[: len(ASPECTS)]
            overall = values[len(ASPECTS)]
            comment, instance_feedback = values[-2], values[-1]
            if pos in submitted:
                gr.Warning("You already submitted this instance. It cannot be edited.")
                return {drafts_state: drafts}
            if overall is None or any(pref is None for pref in aspect_prefs):
                gr.Warning("Answer the overall question and every aspect before submitting.")  # fmt: skip
                return {drafts_state: drafts}
            duration_ms = int((datetime.datetime.now().timestamp() - task_start) * 1000)
            record = build_record(tasks[pos], ids, language, aspect_prefs, overall, comment, instance_feedback, duration_ms)  # fmt: skip
            save_annotation(scheduler, root_dir, language, ids["session_id"], record)
            submitted = submitted | {pos}
            saved = len(submitted)
            gr.Success(f"Submitted! {saved} done so far. Loading the next one.")
            new_pos = min(pos + 1, len(tasks))
            return {
                pos_state: new_pos,
                submitted_state: submitted,
                drafts_state: drafts,
                header: progress_header(saved, start),
                finish_button: gr.update(interactive=finish_ready(saved, start)),
                **render_instance(new_pos, tasks, drafts),
            }

        def on_tick(submitted, start):
            saved = len(submitted)
            return {header: progress_header(saved, start), finish_button: gr.update(interactive=finish_ready(saved, start))}  # fmt: skip

        def on_finish():
            return {task_col: gr.update(visible=False), feedback_col: gr.update(visible=True)}  # fmt: skip

        def on_submit_feedback(submitted, completion_code, language, ids, feedback):
            save_session_feedback(scheduler, root_dir, language, ids, feedback)
            try:
                scheduler.trigger().result()
            except Exception as e:
                log.warning(f"Final commit trigger failed ({type(e).__name__}); scheduler will still commit")  # fmt: skip
            link = f"https://app.prolific.com/submissions/complete?cc={completion_code}"
            done_md = f"### Thank you\nYou submitted **{len(submitted)}** comparisons. Click below to register your submission on Prolific:\n\n## [Return to Prolific]({link})"  # fmt: skip
            return {feedback_col: gr.update(visible=False), done_col: gr.update(visible=True), done_markdown: done_md}  # fmt: skip

        # fmt: off
        app.load(on_load, outputs=[ids_state, lang_state, code_state, consent_check])
        consent_check.change(ready_to_start, [consent_check, pid_box], start_button)
        pid_box.change(ready_to_start, [consent_check, pid_box], start_button)
        start_button.click(on_start, inputs=[pid_box, ids_state, lang_state], outputs=[consent_col, task_col, ids_state, tasks_state, start_state, pos_state, submitted_state, drafts_state, sidebar_pid, header, finish_button, *view_outputs])
        back_button.click(on_back, inputs=[pos_state, tasks_state, drafts_state, *value_widgets], outputs=[pos_state, drafts_state, *view_outputs])
        next_button.click(on_next, inputs=[pos_state, tasks_state, drafts_state, *value_widgets], outputs=[pos_state, drafts_state, *view_outputs])
        submit_button.click(on_submit, inputs=[pos_state, tasks_state, submitted_state, start_state, task_start_state, ids_state, lang_state, drafts_state, *value_widgets], outputs=[pos_state, submitted_state, drafts_state, header, finish_button, *view_outputs])
        finish_button.click(on_finish, outputs=[task_col, feedback_col])
        submit_feedback_button.click(on_submit_feedback, inputs=[submitted_state, code_state, lang_state, ids_state, process_feedback_box], outputs=[feedback_col, done_col, done_markdown])
        gr.Timer(30).tick(on_tick, inputs=[submitted_state, start_state], outputs=[header, finish_button])
        # fmt: on

    return app


def build_comparison_tasks(records: list[dict], pid: str) -> list[dict]:
    """Expand instances into blinded, position-randomized pairwise tasks for one participant."""
    tasks = []
    for record in records:
        for system_a, system_b in PAIRS:
            comparison_id = f"{record['source_id']}::{system_a}_vs_{system_b}"
            left, right = system_a, system_b
            if stable_seed(pid, comparison_id) % 2:
                left, right = right, left
            tasks.append(
                {
                    "comparison_id": comparison_id,
                    "source_id": record["source_id"],
                    "seed_prompt": record["seed_prompt"],
                    "pair": f"{system_a}_vs_{system_b}",
                    "system_left": left,
                    "system_right": right,
                    "messages_left": record[f"{left}_messages"],
                    "messages_right": record[f"{right}_messages"],
                }
            )
    return tasks


def get_coverage(output_repo: str, language: str, local_dir: Path) -> dict:
    """Map each comparison_id to the set of distinct prolific_pids that submitted it.

    Local per-session files hold every annotator's live submissions on this Space, so counts
    are current; the Hub is read only to recover counts committed before a restart.
    """
    coverage = defaultdict(set)
    for path in local_dir.glob("*.jsonl"):
        for row in srsly.read_jsonl(path):
            if row.get("prolific_pid"):
                coverage[row["comparison_id"]].add(row["prolific_pid"])
    try:
        existing = load_dataset(output_repo, data_files=f"{language}/*.jsonl", split="train")  # fmt: skip
        for row in existing:
            if row["prolific_pid"]:
                coverage[row["comparison_id"]].add(row["prolific_pid"])
    except Exception as e:
        log.info(f"No existing annotations at {output_repo}:{language} ({type(e).__name__})")  # fmt: skip
    return coverage


def build_record(
    task,
    ids,
    language,
    aspect_prefs,
    overall,
    comment,
    instance_feedback,
    duration_ms,
) -> dict:
    """Assemble one annotation row from the widget values."""
    return {
        "comparison_id": task["comparison_id"],
        "source_id": task["source_id"],
        "language": language,
        "seed_prompt": task["seed_prompt"],
        "pair": task["pair"],
        "system_left": task["system_left"],
        "system_right": task["system_right"],
        "overall": SCALE[overall],
        "aspects": {aspect: SCALE[aspect_prefs[i]] for i, aspect in enumerate(ASPECTS)},
        "comment": comment or "",
        "instance_feedback": instance_feedback or "",
        "winner_system": resolve_winner(task, overall),
        "prolific_pid": ids["prolific_pid"],
        "study_id": ids["study_id"],
        "session_id": ids["session_id"],
        "annotated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "duration_ms": duration_ms,
    }


def save_annotation(
    scheduler: CommitScheduler,
    root_dir: Path,
    language: str,
    session_id: str,
    record: dict,
) -> None:
    """Append a judgment to the session file under the scheduler lock."""
    lang_dir = root_dir / language
    lang_dir.mkdir(parents=True, exist_ok=True)
    with scheduler.lock:
        with open(lang_dir / f"{session_id}.jsonl", "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_session_feedback(
    scheduler: CommitScheduler,
    root_dir: Path,
    language: str,
    ids: dict,
    feedback: str,
) -> None:
    """Append the participant's process feedback to a separate session file."""
    feedback_dir = root_dir / "_feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "prolific_pid": ids["prolific_pid"],
        "study_id": ids["study_id"],
        "session_id": ids["session_id"],
        "language": language,
        "feedback": feedback or "",
        "submitted_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with scheduler.lock:
        with open(feedback_dir / f"{ids['session_id']}.jsonl", "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_winner(task: dict, overall: str) -> str | None:
    value = SCALE[overall]
    if value.startswith("tie"):
        return None
    return task["system_left"] if value in ("strong_a", "a") else task["system_right"]


def capture_prolific_ids(request: gr.Request) -> dict:
    query = dict(request.query_params or {})
    return {
        "prolific_pid": query.get("PROLIFIC_PID", ""),
        "study_id": query.get("STUDY_ID", ""),
        "session_id": query.get("SESSION_ID") or uuid.uuid4().hex,
    }


def stable_seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "big")


def consent_label(language: str) -> str:
    return f"I am a fluent or native speaker of {language} and I consent to take part."


if __name__ == "__main__":
    main()
