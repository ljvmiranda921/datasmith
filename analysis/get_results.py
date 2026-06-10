import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

# Each task name ends with a language tag (e.g. "global_mmlu_fr"); group tasks under one of
# these shared prefixes so the same eval lines up across languages.
EVAL_PREFIXES = [
    "global_mmlu",
    "global_piqa",
    "culturalbench_easy",
    "culturalbench_hard",
]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Summarize benchmark scores into a Markdown table, per language and per eval.")
    parser.add_argument("--input_hf_repo_id", required=True, help="HuggingFace dataset holding the scores (data/*.jsonl).")
    parser.add_argument("--model_substring", nargs="+", required=True, help="One or more substrings matched against each result's revision. Several substrings are compared side by side.")
    parser.add_argument("--aggregate_per_language", action="store_true", help="Collapse the evals into one score per language, averaged across evals.")
    parser.add_argument("--output_path", default=None, help="Where to write the Markdown table. Prints to stdout if unset.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    scores = load_scores(args.input_hf_repo_id)
    table = summarize_scores(scores, args.model_substring, aggregate_per_language=args.aggregate_per_language)  # fmt: skip
    markdown = table.to_markdown()
    if args.output_path:
        Path(args.output_path).write_text(markdown)
    print(markdown)


def load_scores(repo_id: str) -> pd.DataFrame:
    """Download every data/*.jsonl shard from the results dataset into one frame, scale
    scores to 0-100, and group each task under its shared eval prefix."""
    api = HfApi()
    files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith("data/") and f.endswith(".jsonl")]  # fmt: skip
    frames = [pd.read_json(hf_hub_download(repo_id, f, repo_type="dataset"), lines=True) for f in files]  # fmt: skip
    scores = pd.concat(frames, ignore_index=True)
    scores["language"] = scores["metadata"].apply(lambda meta: meta["language"])
    scores["eval"] = scores["task"].apply(lambda task: next((prefix for prefix in EVAL_PREFIXES if task.startswith(prefix)), task))  # fmt: skip
    scores["score"] = scores["score"] * 100
    return scores


def summarize_scores(scores: pd.DataFrame, substrings: list[str], aggregate_per_language: bool = False) -> pd.DataFrame:  # fmt: skip
    scores = scores.copy()
    scores["group"] = scores["revision"].apply(lambda rev: next((sub for sub in substrings if sub in rev), None))  # fmt: skip
    scores["trial"] = scores["metadata"].apply(
        lambda meta: meta.get("trial_name") or ""
    )
    scores = scores[scores["group"].notna()]

    # One overall score per run and eval: subject accuracies weighted by their sample count.
    scores["weighted"] = scores["score"] * scores["n_samples"]
    runs = scores.groupby(["group", "language", "eval", "revision", "trial"], as_index=False).agg(weighted=("weighted", "sum"), n_samples=("n_samples", "sum"))  # fmt: skip
    runs["score"] = runs["weighted"] / runs["n_samples"]

    if aggregate_per_language:
        # Average the evals into one score per run, then index by language alone.
        runs = runs.groupby(["group", "language", "revision", "trial"], as_index=False)["score"].mean()  # fmt: skip
        index = ["language"]
    else:
        index = ["language", "eval"]

    # Mean and spread across the runs (trials).
    agg = runs.groupby([*index, "group"])["score"].agg(["mean", "std", "count"]).reset_index()  # fmt: skip
    agg["cell"] = [
        f"{mean:.2f} ± {std:.2f} (n={trials})" if trials > 1 else f"{mean:.2f}"
        for mean, std, trials in zip(agg["mean"], agg["std"], agg["count"].astype(int))
    ]

    table = agg.pivot(index=index, columns="group", values="cell").reindex(
        columns=substrings
    )
    if aggregate_per_language:
        return table.reindex(sorted(table.index))
    order = [(lang, ev) for lang in sorted({lang for lang, _ in table.index}) for ev in EVAL_PREFIXES]  # fmt: skip
    return table.reindex([row for row in order if row in table.index])


if __name__ == "__main__":
    main()
