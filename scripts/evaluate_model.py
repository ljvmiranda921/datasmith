import argparse
import json
import logging
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, list_repo_refs
from huggingface_hub.utils import HfHubHTTPError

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
    parser.add_argument("--submit_slurm", action="store_true", help="If set, will submit Slurm job per matching revision. The default is to run sequentially in the current machine.")
    parser.add_argument("--limit", type=int, default=None, help="Number of instances to evaluate (for testing only).")
    parser.add_argument("--push_to_hub", default=None, help="HuggingFace dataset to push results to.")
    parser.add_argument("--output_dir", default="results", help="Where lm-eval writes results JSON.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    # Get matching revisions
    refs = list_repo_refs(args.hf_repo_id)
    revisions = sorted(branch.name for branch in refs.branches if args.revision_substring in branch.name)  # fmt: skip
    if not revisions:
        log.warning(
            f"No revisions in {args.hf_repo_id} match '{args.revision_substring}'"
        )
        return

    log.info(f"{len(revisions)} revision(s) match '{args.revision_substring}'")
    for revision in revisions:
        if args.submit_slurm:
            language = ISO3_TO_LANG[revision.rsplit("-", 1)[-1]]
            log.info(f"Submitting Slurm job for {revision} ({language})")
            subprocess.run(
                [
                    "sbatch",
                    "--gpus=1",
                    "experiments/slurm_submit.isambard",
                    "experiments/jobs/eval_models.sh",
                    revision,
                ],
                check=True,
            )

        else:
            evaluate(
                args.hf_repo_id,
                revision=revision,
                limit=args.limit,
                output_dir=args.output_dir,
                results_repo=args.push_to_hub,
            )


def evaluate(
    repo_id: str,
    *,
    revision: str,
    limit: int | None,
    output_dir: str,
    results_repo: str | None,
):
    """Run lm-eval within a machine, and then push the results"""
    language = ISO3_TO_LANG[revision.rsplit("-", 1)[-1]]
    tasks = [task for task in TASKS_DICT[language].values() if task]
    results_path = Path(output_dir) / revision
    log.info(f"Evaluating {repo_id}@{revision} ({language}) on: {', '.join(tasks)}")

    cmd = [
        # fmt: off
        "lm_eval", "run",          
        "--model", "vllm",
        "--model_args", f"pretrained={repo_id},revision={revision},tokenizer_revision={revision},"
                        f"tensor_parallel_size=1,dtype=bfloat16,max_model_len=4096",
        "--tasks", ",".join(tasks),
        "--include_path", "evals/tasks",
        "--apply_chat_template",          
        "--output_path", str(results_path),
        "--log_samples",
        # fmt: on
    ]

    if limit is not None:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    if results_repo:
        push_results_to_hub(
            results_path,
            hf_repo_id=results_repo,
            model_name=repo_id,
            revision=revision,
            metadata={"language": language},
        )


def push_results_to_hub(
    results_path: Path,
    *,
    hf_repo_id: str,
    model_name: str,
    revision: str,
    metadata: dict,
):
    results_json = max(
        results_path.glob("**/results_*.json"), key=lambda p: p.stat().st_mtime
    )
    data = json.loads(results_json.read_text())

    rows = []
    for task, metrics in data["results"].items():
        benchmark = next((b for b in BENCHMARKS if task.startswith(b)), task)
        n_samples = data.get("n-samples", {}).get(task, {}).get("effective")
        # lm-eval stores each metric as "<metric>,<filter>" with a sibling
        # "<metric>_stderr,<filter>"; pair them so a row carries score AND stderr.
        for key, value in metrics.items():
            if (
                key in ("alias", "sample_len")
                or "_stderr" in key
                or not isinstance(value, (int, float))
            ):
                continue
            metric, _, filt = key.partition(",")
            stderr = metrics.get(f"{metric}_stderr,{filt}")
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
    delay = 5
    for attempt in range(1, 6):
        try:
            api.upload_file(
                path_or_fileobj=str(scores_file),
                path_in_repo=f"data/{revision}.jsonl",
                repo_id=hf_repo_id,
                repo_type="dataset",
            )
            api.upload_folder(
                folder_path=str(results_path),
                path_in_repo=f"samples/{revision}",
                repo_id=hf_repo_id,
                repo_type="dataset",
                allow_patterns=["**/samples_*.jsonl"],
            )
            return
        except HfHubHTTPError as error:
            if attempt == 5:
                raise
            log.warning(f"Push failed for {revision} (attempt {attempt}/5); retrying in {delay}s: {error}")  # fmt: skip
            time.sleep(delay)
            delay *= 2


if __name__ == "__main__":
    main()
