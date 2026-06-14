import argparse
import hashlib
import json
import logging
import subprocess
from pathlib import Path

from huggingface_hub import HfApi, list_repo_refs
from huggingface_hub.utils import HfHubHTTPError
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Maps a language to the relevant benchmark subset
TASKS_DICT = {
    "Arabic": {
        "mmlu": "global_mmlu_ar",
        "piqa": "global_piqa_prompted_arb_arab",
        "culturalbench_easy": None,
        "culturalbench_hard": None,
    },
    "German": {
        "mmlu": "global_mmlu_de",
        "piqa": "global_piqa_prompted_deu_latn",
        "culturalbench_easy": "culturalbench_easy_germany",
        "culturalbench_hard": "culturalbench_hard_germany",
    },
    "French": {
        "mmlu": "global_mmlu_fr",
        "piqa": "global_piqa_prompted_fra_latn_fran",
        "culturalbench_easy": "culturalbench_easy_france",
        "culturalbench_hard": "culturalbench_hard_france",
    },
    "Spanish": {
        "mmlu": "global_mmlu_es",
        "piqa": "global_piqa_prompted_spa_latn_spai",
        "culturalbench_easy": "culturalbench_easy_spain",
        "culturalbench_hard": "culturalbench_hard_spain",
    },
    "Japanese": {
        "mmlu": "global_mmlu_ja",
        "piqa": "global_piqa_prompted_jpn_jpan",
        "culturalbench_easy": "culturalbench_easy_japan",
        "culturalbench_hard": "culturalbench_hard_japan",
    },
    "Czech": {
        "mmlu": "global_mmlu_full_cs",
        "piqa": "global_piqa_prompted_ces_latn",
        "culturalbench_easy": "culturalbench_easy_czech_republic",
        "culturalbench_hard": "culturalbench_hard_czech_republic",
    },
    "Indonesian": {
        "mmlu": "global_mmlu_id",
        "piqa": "global_piqa_prompted_ind_latn",
        "culturalbench_easy": "culturalbench_easy_indonesia",
        "culturalbench_hard": "culturalbench_hard_indonesia",
    },
    "Tagalog": {
        "mmlu": "global_mmlu_full_fil",
        "piqa": "global_piqa_prompted_tgl_latn",
        "culturalbench_easy": "culturalbench_easy_philippines",
        "culturalbench_hard": "culturalbench_hard_philippines",
    },
    "Cebuano": {
        "mmlu": None,
        "piqa": None,
        "culturalbench_easy": "culturalbench_easy_philippines",
        "culturalbench_hard": "culturalbench_hard_philippines",
    },
    "Swahili": {
        "mmlu": "global_mmlu_sw",
        "piqa": "global_piqa_prompted_swh_latn",
        "culturalbench_easy": None,
        "culturalbench_hard": None,
    },
    "Yoruba": {
        "mmlu": "global_mmlu_yo",
        "piqa": "global_piqa_prompted_yor_latn",
        "culturalbench_easy": "culturalbench_easy_nigeria",
        "culturalbench_hard": "culturalbench_hard_nigeria",
    },
}

ISO3_TO_LANG = {
    "ara": "Arabic",
    "deu": "German",
    "fra": "French",
    "spa": "Spanish",
    "jpn": "Japanese",
    "ces": "Czech",
    "ind": "Indonesian",
    "tgl": "Tagalog",
    "ceb": "Cebuano",
    "swa": "Swahili",
    "yor": "Yoruba",
}

BENCHMARKS = ("global_mmlu", "global_piqa", "culturalbench")


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Evaluate a model on a set of multilingual benchmarks.")
    parser.add_argument("--hf_repo_id", type=str, default="ljvmiranda921/gsd-sft-dev", help="HuggingFace repository for the model to evaluate")
    parser.add_argument("--revision_substring", type=str, default="master", help="Revision substring to search and evaluate.")
    parser.add_argument("--base_model", type=str, default=None, help="If set, evaluate this untuned base model per language instead of searching revisions. Append '::<iso3>' to restrict to one language, e.g. 'google/gemma-3-12b-it::tgl'.")
    parser.add_argument("--trial_name", type=str, default=None, help="Label for a repeat run. Hashes to a fixed seed, tags results with it, and writes a separate file so trials don't overwrite each other.")
    parser.add_argument("--submit_slurm", action="store_true", help="If set, will submit one Slurm job per unit (revision, or language in base-model mode). The default is to run sequentially in the current machine.")
    parser.add_argument("--limit", type=int, default=None, help="Number of instances to evaluate (for testing only).")
    parser.add_argument("--push_to_hub", default=None, help="HuggingFace dataset to push results to.")
    parser.add_argument("--output_dir", default="results", help="Where lm-eval writes results JSON.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    seed = None
    if args.trial_name:
        seed = int(hashlib.sha256(args.trial_name.encode()).hexdigest(), 16) % (2**31)

    if args.base_model:
        model, _, only_iso3 = args.base_model.partition("::")
        codes = [only_iso3] if only_iso3 else list(ISO3_TO_LANG)
        for iso3 in codes:
            language = ISO3_TO_LANG[iso3]
            if args.submit_slurm:
                log.info(f"Submitting Slurm job for base model on {language}")
                submit_slurm_job("--base_model", f"{model}::{iso3}", trial_name=args.trial_name)  # fmt: skip
            else:
                evaluate(model, language=language, name=f"base_{iso3}", seed=seed, trial_name=args.trial_name, limit=args.limit, output_dir=args.output_dir, results_repo=args.push_to_hub)  # fmt: skip
        return

    refs = list_repo_refs(args.hf_repo_id)
    revisions = sorted(branch.name for branch in refs.branches if args.revision_substring in branch.name)  # fmt: skip
    if not revisions:
        log.warning(f"No revisions in {args.hf_repo_id} match '{args.revision_substring}'")  # fmt: skip
        return

    log.info(f"{len(revisions)} revision(s) match '{args.revision_substring}'")
    for revision in revisions:
        language = ISO3_TO_LANG[revision.rsplit("-", 1)[-1]]
        if args.submit_slurm:
            log.info(f"Submitting Slurm job for {revision} ({language})")
            submit_slurm_job("--revision_substring", revision, trial_name=args.trial_name)  # fmt: skip
        else:
            evaluate(args.hf_repo_id, language=language, revision=revision, seed=seed, trial_name=args.trial_name, limit=args.limit, output_dir=args.output_dir, results_repo=args.push_to_hub)  # fmt: skip


def submit_slurm_job(*worker_args: str, trial_name: str | None):
    """Submit one eval job to Slurm, forwarding the trial name so the worker derives the
    same seed."""
    cmd = [
        "sbatch",
        "--gpus=1",
        "experiments/slurm_submit.isambard",
        "experiments/jobs/eval_models.sh",
        *worker_args,
    ]
    if trial_name:
        cmd += ["--trial_name", trial_name]
    subprocess.run(cmd, check=True)


def evaluate(
    model: str,
    *,
    language: str,
    revision: str = "main",
    name: str | None = None,
    seed: int | None,
    trial_name: str | None,
    limit: int | None,
    output_dir: str,
    results_repo: str | None,
):
    name = name or revision
    tasks = [task for task in TASKS_DICT[language].values() if task]
    result_id = f"{name}-{trial_name}" if trial_name else name
    log.info(f"Evaluating {model}@{revision} ({language}) on: {', '.join(tasks)}")
    results_path = run_lm_eval(model, revision=revision, tasks=tasks, seed=seed, limit=limit, output_dir=output_dir, result_id=result_id)  # fmt: skip
    if results_repo:
        push_results_to_hub(results_path, hf_repo_id=results_repo, model_name=model, revision=name, result_id=result_id, language=language, seed=seed, trial_name=trial_name)  # fmt: skip


def run_lm_eval(
    model: str,
    *,
    revision: str,
    tasks: list[str],
    seed: int | None,
    limit: int | None,
    output_dir: str,
    result_id: str,
) -> Path:
    """Run lm-eval on one model+revision and return the directory holding its results JSON."""
    results_path = Path(output_dir) / result_id
    cmd = [
        # fmt: off
        "lm_eval", "run",
        "--model", "vllm",
        "--model_args", f"pretrained={model},revision={revision},tokenizer_revision={revision},"
                        f"tensor_parallel_size=1,dtype=bfloat16,max_model_len=4096",
        "--tasks", ",".join(tasks),
        "--include_path", "evals/tasks",
        "--apply_chat_template",
        "--output_path", str(results_path),
        "--log_samples",
        # fmt: on
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    return results_path


def push_results_to_hub(
    results_path: Path,
    *,
    hf_repo_id: str,
    model_name: str,
    revision: str,
    result_id: str,
    language: str,
    seed: int | None,
    trial_name: str | None,
):
    results_json = max(results_path.glob("**/results_*.json"), key=lambda p: p.stat().st_mtime)  # fmt: skip
    data = json.loads(results_json.read_text())

    metadata = {"language": language}
    if trial_name:
        metadata["seed"] = seed
        metadata["trial_name"] = trial_name

    rows = []
    for task, metrics in data["results"].items():
        benchmark = next((b for b in BENCHMARKS if task.startswith(b)), task)
        n_samples = data.get("n-samples", {}).get(task, {}).get("effective")
        for key, value in metrics.items():
            if (
                key in ("alias", "sample_len")
                or "_stderr" in key
                or not isinstance(value, (int, float))
            ):
                continue
            metric, _, _filter = key.partition(",")
            stderr = metrics.get(f"{metric}_stderr,{_filter}")
            rows.append(
                {
                    "benchmark": benchmark,
                    "model_name": model_name,
                    "revision": revision,
                    "task": task,
                    "metric": metric,
                    "score": value,
                    "stderr": stderr if isinstance(stderr, (int, float)) else None,
                    "n_samples": n_samples,
                    "metadata": metadata,
                }
            )

    scores_file = results_path / "scores.jsonl"
    scores_file.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows))  # fmt: skip

    # Upload to HF
    api = HfApi()
    api.create_repo(repo_id=hf_repo_id, repo_type="dataset", exist_ok=True)
    for attempt in Retrying(
        retry=retry_if_exception_type(HfHubHTTPError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=5),
        before_sleep=lambda state: log.warning(f"Push failed for {result_id} (attempt {state.attempt_number}/5); retrying in {state.next_action.sleep:.0f}s: {state.outcome.exception()}"),  # fmt: skip
        reraise=True,
    ):
        with attempt:
            api.upload_file(
                path_or_fileobj=str(scores_file),
                path_in_repo=f"data/{result_id}.jsonl",
                repo_id=hf_repo_id,
                repo_type="dataset",
            )
            api.upload_folder(
                folder_path=str(results_path),
                path_in_repo=f"samples/{result_id}",
                repo_id=hf_repo_id,
                repo_type="dataset",
                allow_patterns=["**/samples_*.jsonl"],
            )


if __name__ == "__main__":
    main()
