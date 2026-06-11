"""Best-effort re-parse of the generative evals (Global PIQA, CulturalBench-Hard).

lm-eval's extractors expect English/Latin answers, so a model that replies in the target
language ("Faux", "أ", "Falsch") is scored 0 even when right. This re-parses the saved
generations with a language-aware extractor and uploads the result as a new "best-effort"
revision, leaving the originals (which fairly penalize not following the answer format)
untouched.

Done with the help of Claude
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

# Localized words for the CulturalBench-Hard True/False answer.
TRUE_WORDS = ["true", "vrai", "wahr", "verdadero", "pravda", "正しい", "本当", "はい", "صحيح"]  # fmt: skip
FALSE_WORDS = ["false", "faux", "falsch", "falso", "lež", "lez", "nepravda", "間違", "誤", "いいえ", "خطأ"]  # fmt: skip

# Localized option letters for Global PIQA (Arabic labels its choices أ ب ج د).
ARABIC_LETTERS = {"أ": "A", "إ": "A", "ب": "B", "ج": "C", "د": "D"}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Re-parse Global PIQA and CulturalBench-Hard from stored generations into best-effort revisions.")
    parser.add_argument("--input_hf_repo_id", required=True, help="HuggingFace dataset holding the scores and samples.")
    parser.add_argument("--revision_substring", default="", help="Only re-parse revisions whose data file matches this substring. Default is all.")
    parser.add_argument("--push", action="store_true", help="Upload each best-effort result as a new data file (revision tagged 'best-effort'). The default only prints old vs new.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    api = HfApi()
    all_files = api.list_repo_files(args.input_hf_repo_id, repo_type="dataset")
    data_files = sorted(f for f in all_files if f.startswith("data/") and f.endswith(".jsonl") and args.revision_substring in f and "best-effort" not in f)  # fmt: skip

    report = []
    for data_file in data_files:
        report += build_best_effort_revision(api, all_files, args.input_hf_repo_id, data_file, push=args.push)  # fmt: skip

    print(pd.DataFrame(report).to_markdown(index=False))


def build_best_effort_revision(api, all_files, repo_id, data_file, *, push):
    """Build a best-effort copy of one revision: keep MMLU and CulturalBench-Easy as they
    are, replace PIQA and CulturalBench-Hard with the re-parsed scores, rename the revision
    with a 'best-effort' tag, and (with push) upload it as a new data file. The original is
    left untouched. Return one summary row per re-scored eval."""
    revision = Path(data_file).stem
    prefix, iso3 = revision.rsplit("-", 1)
    best_effort = f"{prefix}-best-effort-{iso3}"
    rows = [json.loads(line) for line in Path(hf_hub_download(repo_id, data_file, repo_type="dataset")).read_text().splitlines()]  # fmt: skip

    summary = []
    for row in rows:
        row["revision"] = best_effort
        task = row["task"]
        if task.startswith("global_piqa"):
            new_score, n, parsed = score_piqa(load_samples(all_files, repo_id, revision, task))  # fmt: skip
        elif task.startswith("culturalbench_hard"):
            new_score, n, parsed = score_culturalbench_hard(load_samples(all_files, repo_id, revision, task))  # fmt: skip
        else:
            continue
        summary.append({"revision": best_effort, "task": task, "old": round(row["score"] * 100, 1), "new": round(new_score * 100, 1), "n": n, "parsed": parsed})  # fmt: skip
        row["score"], row["stderr"], row["n_samples"] = new_score, None, n

    if push and summary:
        out = Path(f"/tmp/{best_effort}.jsonl")
        out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
        api.upload_file(path_or_fileobj=str(out), path_in_repo=f"data/{best_effort}.jsonl", repo_id=repo_id, repo_type="dataset")  # fmt: skip
    return summary


def load_samples(all_files, repo_id, revision, task) -> pd.DataFrame:
    """Download the per-sample log for one revision and task."""
    match = [f for f in all_files if f.startswith(f"samples/{revision}/") and f"samples_{task}_" in f]  # fmt: skip
    return pd.read_json(hf_hub_download(repo_id, match[0], repo_type="dataset"), lines=True)


def score_piqa(samples: pd.DataFrame) -> tuple[float, int, int]:
    """Re-extract the chosen letter from each PIQA generation and return (accuracy,
    n_samples, n_parsed)."""
    correct = parsed = 0
    for _, sample in samples.iterrows():
        letter = extract_letter(sample["resps"][0][0])
        parsed += letter is not None
        correct += letter == sample["target"]
    return correct / len(samples), len(samples), parsed


def score_culturalbench_hard(samples: pd.DataFrame) -> tuple[float, int, int]:
    """Re-extract True/False from each generation and recompute the all-four-correct score
    per question. Return (accuracy, n_samples, n_parsed)."""
    by_question = defaultdict(list)
    parsed = 0
    for _, sample in samples.iterrows():
        question_idx, gold = sample["target"].split("_", 1)
        predicted = extract_bool(sample["resps"][0][0])
        parsed += predicted is not None
        by_question[question_idx].append(predicted == gold)
    correct = sum(all(question) for question in by_question.values())
    return correct / len(by_question), len(samples), parsed


def extract_letter(text: str) -> str | None:
    """Pull the answer letter (A-D) from a PIQA generation, reading the tail after the last
    colon first and accepting Arabic option letters."""
    for chunk in (re.split(r"[:：]\s*", text)[-1], text):
        latin = re.findall(r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])", chunk)
        if latin:
            return latin[-1].upper()
        arabic = re.findall(r"(?:^|\s)([أإبجد])(?:\s|$|\.|۔)", chunk)
        if arabic:
            return ARABIC_LETTERS[arabic[-1]]
    return None


def extract_bool(text: str) -> str | None:
    """Map a True/False generation to 'True' or 'False' across languages; return None when
    the text states both (e.g. echoes 'True or False:') or neither."""
    lowered = text.lower()
    has_true = any(word in lowered for word in TRUE_WORDS)
    has_false = any(word in lowered for word in FALSE_WORDS)
    if has_true and not has_false:
        return "True"
    if has_false and not has_true:
        return "False"
    return None


if __name__ == "__main__":
    main()
