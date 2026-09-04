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

# PAIRS = (("smith", "teacher"),("smith", "translate"))
PAIRS = (("smith", "teacher"),)

ASPECTS = ("naturalness", "cultural_appropriateness", "instruction_following", "coherence")  # fmt: skip
ASPECT_PROMPTS = {
    "naturalness": "Sounds natural and human-like, the way a native or fluent speaker would write, without translationese or unnecessary repetition of phrases or ideas.",  # fmt: skip
    "cultural_appropriateness": "References, names, and scenarios fit the language community and feel contextually appropriate.",  # fmt: skip
    "instruction_following": "The assistant follows the instructions and requests the user makes throughout the conversation.",  # fmt: skip
    "coherence": "The conversation stays focused on the topic or transitions logically, without drifting or losing the thread.",  # fmt: skip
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

GUIDELINE_URL = "https://docs.google.com/document/d/1OfyOu7t27eowMJgUujcco2_l6rWk8f6egHAkluf7_qQ/edit?usp=sharing"

CONSENT_LABEL = (
    "I am a fluent or native speaker of {language} and I consent to take part."
)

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
    "Work through all your comparisons at your own pace. You can close the tab and return "
    "later with the same ID to continue where you left off; the progress bar shows how many remain.\n\n"
    "**Buttons:**\n"
    "- **Back**: go back to the previous comparison\n"
    "- **Next**: go to the next comparison\n"
    "- **Submit**: submit your judgment for this comparison (cannot be edited afterwards!)"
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
    parser = argparse.ArgumentParser(description="Pairwise human-evaluation UI.")
    parser.add_argument("--input_dataset", default="ljvmiranda921/gsd-humaneval-instances", help="HuggingFace dataset with per-language configs of joined instances.")
    parser.add_argument("--language", required=True, help="Config (language) to serve, e.g. 'Yoruba'.")
    parser.add_argument("--split", default="train", help="Dataset split to load.")
    parser.add_argument("--limit", type=int, default=None, help="Serve at most N instances.")
    parser.add_argument("--output_repo", default="ljvmiranda921/gsd-humaneval-annotations", help="Private dataset the annotations are committed to (config per language).")
    parser.add_argument("--output_dir", default="data/humaneval_annotations", help="Local folder the session JSONLs are written to.")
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
        output_repo=args.output_repo,
        output_dir=args.output_dir,
        commit_every=args.commit_every,
        annotators_per_comparison=args.annotators_per_comparison,
        default_language=args.language,
    )
    app.launch(server_port=args.port)


def build_app(
    records_by_language: dict[str, list[dict]],
    output_repo: str,
    output_dir: str,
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

    def elapsed_header(start: float) -> str:
        """Render the elapsed-minutes line for the current session"""
        minutes = (
            int((datetime.datetime.now().timestamp() - start) / 60) if start else 0
        )
        return f"**{minutes} min elapsed**"

    def progress_bar(done: int, total: int) -> str:
        """Render an HTML progress bar of comparisons completed out of the annotator's total"""
        pct = int(100 * done / total) if total else 0
        return (
            f'<div style="background:#f4f2ee;border:1.5px solid #1a1a1a;height:20px;width:100%;">'
            f'<div style="background:#254eff;height:100%;width:{pct}%;"></div></div>'
            f'<div style="text-align:center;margin-top:4px;color:#1a1a1a;">{done} / {total} ({pct}%)</div>'
        )

    DONE_MESSAGE = "### Thank you\nYou've completed all your instances. You can close this tab."  # fmt: skip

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
        pos_state = gr.State(0)
        submitted_state = gr.State(set())
        drafts_state = gr.State({})
        start_state = gr.State(0.0)
        task_start_state = gr.State(0.0)
        done_base_state = gr.State(0)
        total_state = gr.State(0)

        with gr.Sidebar():
            gr.Markdown("## Human Evaluation of LLM-Generated Conversations")
            sidebar_pid = gr.Markdown()
            gr.Markdown("**Progress**")
            progress = gr.HTML()
            header = gr.Markdown()
            gr.Markdown(f"{GENERAL_INSTRUCTIONS}\n\n{SAFETY_WARNING}")
            gr.Markdown(f"[Annotation guidelines]({GUIDELINE_URL})")

        with gr.Column(visible=True) as consent_col:
            gr.Markdown(WELCOME_MESSAGE)
            pid_box = gr.Textbox(
                label="Your annotator ID",
                info="Paste the ID we sent you, exactly as it appears (it is case-sensitive). Use the same ID every time so your progress is saved.",  # fmt: skip
                placeholder="e.g. gloomy_einstein",
            )
            consent_check = gr.Checkbox(label="I consent to take part.")
            start_button = gr.Button("Start", variant="primary", interactive=False)

        with gr.Column(visible=False) as task_col:
            seed_md = gr.Markdown(height=200, container=True)
            gr.Markdown("**System A** is on the left, **System B** is on the right.")
            with gr.Row():
                # fmt: off
                left_chat = gr.Chatbot(label="System A", height=460, type="messages", feedback_options=None)
                right_chat = gr.Chatbot(label="System B", height=460, type="messages", feedback_options=None)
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
                label="Optional: Do you have any feedback regarding this comparison? (e.g., incomprehensible, wrong language, off-topic)",  # fmt: skip
                lines=2,
            )
            with gr.Row():
                back_button = gr.Button("Back")
                next_button = gr.Button("Next")
                submit_button = gr.Button("Submit", variant="primary")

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
                lang_state: language,
                consent_check: gr.update(label=CONSENT_LABEL.format(language=language)),
            }

        def ready_to_start(consent, pid):
            return gr.update(interactive=consent and bool(pid.strip()))

        def on_start(pid, language):
            pid = pid.strip()
            ids = {"annotator_id": pid, "session_id": uuid.uuid4().hex}
            coverage = get_coverage(output_repo, language, root_dir / language)
            all_tasks = build_comparison_tasks(records_by_language[language], pid)
            total = len(all_tasks)
            done_base = sum(1 for task in all_tasks if pid in coverage[task["comparison_id"]])  # fmt: skip
            tasks = [
                task
                for task in all_tasks
                if pid not in coverage[task["comparison_id"]]
                and len(coverage[task["comparison_id"]]) < annotators_per_comparison
            ]
            random.Random(ids["session_id"]).shuffle(tasks)
            tasks.sort(key=lambda task: len(coverage[task["comparison_id"]]), reverse=True)  # fmt: skip
            log.info(f"Session for id={pid} language={language}: {done_base}/{total} already done, {len(tasks)} queued")  # fmt: skip
            start = datetime.datetime.now().timestamp()
            if not tasks:
                return {
                    consent_col: gr.update(visible=False),
                    done_col: gr.update(visible=True),
                    done_markdown: DONE_MESSAGE.format(total=total),
                }
            return {
                consent_col: gr.update(visible=False),
                task_col: gr.update(visible=True),
                ids_state: ids,
                tasks_state: tasks,
                start_state: start,
                pos_state: 0,
                submitted_state: set(),
                drafts_state: {},
                done_base_state: done_base,
                total_state: total,
                sidebar_pid: f"**Annotator:** {pid}",
                header: elapsed_header(start),
                progress: progress_bar(done_base, total),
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

        def on_submit(pos, tasks, submitted, start, task_start, ids, language, done_base, total, drafts, *values):  # fmt: skip
            drafts = {**drafts, pos: list(values)}
            aspect_prefs = values[: len(ASPECTS)]
            overall = values[len(ASPECTS)]
            comment, instance_feedback = values[-2], values[-1]
            if pos in submitted:
                gr.Warning("You already submitted this comparison. It cannot be edited.")  # fmt: skip
                return {drafts_state: drafts}
            if overall is None or any(pref is None for pref in aspect_prefs):
                gr.Warning("Answer the overall question and every aspect before submitting.")  # fmt: skip
                return {drafts_state: drafts}
            duration_ms = int((datetime.datetime.now().timestamp() - task_start) * 1000)
            record = build_record(tasks[pos], ids, language, aspect_prefs, overall, comment, instance_feedback, duration_ms)  # fmt: skip
            save_annotation(scheduler, root_dir, language, ids["session_id"], record)
            submitted = submitted | {pos}
            done = done_base + len(submitted)
            new_pos = min(pos + 1, len(tasks))
            if new_pos >= len(tasks):
                try:
                    scheduler.trigger().result()
                except Exception as e:
                    log.warning(f"Final commit trigger failed ({type(e).__name__}); scheduler will still commit")  # fmt: skip
                return {
                    submitted_state: submitted,
                    drafts_state: drafts,
                    task_col: gr.update(visible=False),
                    done_col: gr.update(visible=True),
                    done_markdown: DONE_MESSAGE.format(total=total),
                }
            gr.Success(f"Submitted! {done} of {total} done.")
            return {
                pos_state: new_pos,
                submitted_state: submitted,
                drafts_state: drafts,
                header: elapsed_header(start),
                progress: progress_bar(done, total),
                **render_instance(new_pos, tasks, drafts),
            }

        def on_tick(start):
            return {header: elapsed_header(start)}

        # fmt: off
        app.load(on_load, outputs=[lang_state, consent_check])
        consent_check.change(ready_to_start, [consent_check, pid_box], start_button)
        pid_box.change(ready_to_start, [consent_check, pid_box], start_button)
        start_button.click(on_start, inputs=[pid_box, lang_state], outputs=[consent_col, task_col, done_col, done_markdown, ids_state, tasks_state, start_state, pos_state, submitted_state, drafts_state, done_base_state, total_state, sidebar_pid, header, progress, *view_outputs])
        back_button.click(on_back, inputs=[pos_state, tasks_state, drafts_state, *value_widgets], outputs=[pos_state, drafts_state, *view_outputs])
        next_button.click(on_next, inputs=[pos_state, tasks_state, drafts_state, *value_widgets], outputs=[pos_state, drafts_state, *view_outputs])
        submit_button.click(on_submit, inputs=[pos_state, tasks_state, submitted_state, start_state, task_start_state, ids_state, lang_state, done_base_state, total_state, drafts_state, *value_widgets], outputs=[pos_state, submitted_state, drafts_state, header, progress, task_col, done_col, done_markdown, *view_outputs])
        gr.Timer(30).tick(on_tick, inputs=[start_state], outputs=[header])
        # fmt: on

    return app


def build_comparison_tasks(records: list[dict], pid: str) -> list[dict]:
    tasks = []
    for record in records:
        for system_a, system_b in PAIRS:
            comparison_id = f"{record['source_id']}::{system_a}_vs_{system_b}"
            left, right = system_a, system_b
            swap = hashlib.sha256(f"{pid}|{comparison_id}".encode()).digest()[0]
            if swap % 2:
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
    coverage = defaultdict(set)
    for path in local_dir.glob("*.jsonl"):
        for row in srsly.read_jsonl(path):
            if row.get("annotator_id"):
                coverage[row["comparison_id"]].add(row["annotator_id"])
    try:
        existing = load_dataset(output_repo, data_files=f"{language}/*.jsonl", split="train")  # fmt: skip
        for row in existing:
            if row.get("annotator_id"):
                coverage[row["comparison_id"]].add(row["annotator_id"])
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
        "annotator_id": ids["annotator_id"],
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
    lang_dir = root_dir / language
    lang_dir.mkdir(parents=True, exist_ok=True)
    with scheduler.lock:
        with open(lang_dir / f"{session_id}.jsonl", "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_winner(task: dict, overall: str) -> str | None:
    value = SCALE[overall]
    if value.startswith("tie"):
        return None
    return task["system_left"] if value in ("strong_a", "a") else task["system_right"]


if __name__ == "__main__":
    main()
