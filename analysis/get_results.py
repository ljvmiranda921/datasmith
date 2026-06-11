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

# High- vs low/mid-resource split; everything below the top tier (Czech included) is Low-Mid.
RESOURCE = {
    "Arabic": "High",
    "German": "High",
    "French": "High",
    "Spanish": "High",
    "Japanese": "High",
    "Czech": "Low-Mid",
    "Indonesian": "Low-Mid",
    "Tagalog": "Low-Mid",
    "Cebuano": "Low-Mid",
    "Swahili": "Low-Mid",
    "Yoruba": "Low-Mid",
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Summarize benchmark scores into a Markdown table, per language and per eval.")
    parser.add_argument("--input_hf_repo_id", required=True, help="HuggingFace dataset holding the scores (data/*.jsonl).")
    parser.add_argument("--model_substring", nargs="+", required=True, help="One or more substrings matched against each result's revision. Several substrings are compared side by side.")
    parser.add_argument("--aggregate", choices=["language", "resource"], default=None, help="Collapse the table to one score per language, or per resource tier (High vs Low-Mid). The default keeps one row per language and eval.")
    parser.add_argument("--output_path", default=None, help="Where to write the Markdown table. Prints to stdout if unset.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    scores = load_scores(args.input_hf_repo_id)
    table = summarize_scores(scores, args.model_substring, aggregate=args.aggregate)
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


def summarize_scores(scores: pd.DataFrame, substrings: list[str], aggregate: str | None = None) -> pd.DataFrame:  # fmt: skip
    """Average each model's score over its trials and lay the substrings out as columns,
    formatting cells as 'mean ± std (n)'. MMLU subjects are first weighted by sample count
    into one accuracy per run; aggregate collapses the evals into one score per language, or
    further into one score per resource tier (each language weighted equally)."""
    scores = scores.copy()
    scores["group"] = scores["revision"].apply(lambda rev: max((sub for sub in substrings if sub in rev), key=len, default=None))  # fmt: skip
    scores["trial"] = scores["metadata"].apply(lambda meta: meta.get("trial_name") or "")
    scores = scores[scores["group"].notna()]

    # One overall score per run and eval: subject accuracies weighted by their sample count.
    scores["weighted"] = scores["score"] * scores["n_samples"]
    runs = scores.groupby(["group", "language", "eval", "revision", "trial"], as_index=False).agg(weighted=("weighted", "sum"), n_samples=("n_samples", "sum"))  # fmt: skip
    runs["score"] = runs["weighted"] / runs["n_samples"]

    if aggregate:
        # Average the evals into one score per language and run (equal weight per eval).
        runs = runs.groupby(["group", "language", "revision", "trial"], as_index=False)["score"].mean()  # fmt: skip

    if aggregate == "resource":
        runs["resource"] = runs["language"].map(RESOURCE)
        index = ["resource"]
    elif aggregate == "language":
        index = ["language"]
    else:
        index = ["language", "eval"]

    # Mean and spread across the pooled runs.
    agg = runs.groupby([*index, "group"])["score"].agg(["mean", "std", "count"]).reset_index()  # fmt: skip
    agg["cell"] = [
        f"{mean:.2f} ± {std:.2f} (n={count})" if count > 1 else f"{mean:.2f}"
        for mean, std, count in zip(agg["mean"], agg["std"], agg["count"].astype(int))
    ]

    table = agg.pivot(index=index, columns="group", values="cell").reindex(columns=substrings)  # fmt: skip
    if aggregate == "resource":
        return table.reindex([tier for tier in ["High", "Low-Mid"] if tier in table.index])
    if aggregate == "language":
        return table.reindex(sorted(table.index))
    order = [(lang, ev) for lang in sorted({lang for lang, _ in table.index}) for ev in EVAL_PREFIXES]  # fmt: skip
    return table.reindex([row for row in order if row in table.index])


if __name__ == "__main__":
    main()
