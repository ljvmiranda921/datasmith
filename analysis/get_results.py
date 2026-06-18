import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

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

LANG_CODE = {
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

HIGH_LANGS = ["Arabic", "German", "French", "Spanish", "Japanese"]
LOW_MID_LANGS = ["Czech", "Indonesian", "Swahili", "Tagalog", "Cebuano", "Yoruba"]
ALL_LANGS = HIGH_LANGS + LOW_MID_LANGS

# Paper benchmarks: culturalbench_easy/hard collapse into one "CulturalBench" column block.
PAPER_BENCHES = [
    ("global_mmlu", "Global MMLU"),
    ("global_piqa", "Global PIQA"),
    ("culturalbench", "CulturalBench"),
]

# Citation keys for the appendix per-bench title rows.
BENCH_CITATIONS = {
    "global_mmlu": "singh-etal-2025-global",
    "global_piqa": "chang2025globalpiqaevaluatingphysical",
    "culturalbench": "chiu-etal-2025-culturalbench",
}

# Maps short method codes (passed via --method_labels) to the LaTeX row labels.
LATEX_LABELS = {
    "base": r"$S_\phi$ (no SFT)",
    "ours": r"\quad + \methodname{} \textbf{(Ours)}",
    "teac": r"\quad + Teacher-only $\Phi_{\emptyset}$",
    "trans": r"\quad + Translate-Train",
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Summarize benchmark scores into a Markdown table, per language and per eval.")
    parser.add_argument("--input_hf_repo_id", required=True, help="HuggingFace dataset holding the scores (data/*.jsonl).")
    parser.add_argument("--model_substring", nargs="+", required=True, help="One or more substrings matched against each result's revision. Several substrings are compared side by side.")
    parser.add_argument("--aggregate", choices=["language", "resource"], default=None, help="Collapse the table to one score per language, or per resource tier (High vs Low-Mid). The default keeps one row per language and eval.")
    parser.add_argument("--paper", action="store_true", help="Output the two paper Markdown tables instead of the default summary.")
    parser.add_argument("--appendix", action="store_true", help="Output the appendix LaTeX: one per-bench block (Avg + per-language) with a grouped High/Low-Mid header and per-column \\best{} highlighting.")
    parser.add_argument("--method_labels", nargs="+", default=None, help="Row labels for paper tables, matching --model_substring order. Defaults to the substrings themselves.")
    parser.add_argument("--resolve_by", choices=["average", "latest"], default="average", help="How to handle reruns (multiple revisions for the same group/language/task). Only affects --paper.")
    parser.add_argument("--output_path", default=Path("analysis/outputs/paper_tables_latex.txt"), help="Where to write the Markdown table. Prints to stdout if unset.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    scores = load_scores(args.input_hf_repo_id)
    if args.appendix:
        labels = args.method_labels or args.model_substring
        markdown = format_appendix(scores, args.model_substring, labels, resolve_by=args.resolve_by)  # fmt: skip
    elif args.paper:
        labels = args.method_labels or args.model_substring
        table1 = format_table1_per_lang(scores, args.model_substring, labels, resolve_by=args.resolve_by)  # fmt: skip
        table2 = format_table2_per_bench(scores, args.model_substring, labels, resolve_by=args.resolve_by)  # fmt: skip
        markdown = f"{table1}\n\n{table2}"
    else:
        markdown = summarize_scores(scores, args.model_substring, aggregate=args.aggregate).to_markdown()  # fmt: skip
    if args.output_path:
        Path(args.output_path).write_text(markdown)
    print(markdown)


def load_scores(repo_id: str) -> pd.DataFrame:
    api = HfApi()
    files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith("data/") and f.endswith(".jsonl")]  # fmt: skip
    frames = [pd.read_json(hf_hub_download(repo_id, f, repo_type="dataset"), lines=True) for f in files]  # fmt: skip
    scores = pd.concat(frames, ignore_index=True)
    scores["language"] = scores["metadata"].apply(lambda meta: meta["language"])
    scores["eval"] = scores["task"].apply(lambda task: next((prefix for prefix in EVAL_PREFIXES if task.startswith(prefix)), task))  # fmt: skip
    scores["score"] = scores["score"] * 100
    return scores


def summarize_scores(scores: pd.DataFrame, substrings: list[str], aggregate: str | None = None) -> pd.DataFrame:  # fmt: skip
    scores = scores.copy()
    scores["group"] = scores["revision"].apply(lambda rev: max((sub for sub in substrings if sub in rev), key=len, default=None))  # fmt: skip
    scores["trial"] = scores["metadata"].apply(lambda meta: meta.get("trial_name") or "")  # fmt: skip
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

    agg = runs.groupby([*index, "group"])["score"].agg(["mean", "std", "count"]).reset_index()  # fmt: skip
    agg["cell"] = [
        f"{mean:.2f} ± {std:.2f} (n={count})" if count > 1 else f"{mean:.2f}"
        for mean, std, count in zip(agg["mean"], agg["std"], agg["count"].astype(int))
    ]

    table = agg.pivot(index=index, columns="group", values="cell").reindex(columns=substrings)  # fmt: skip
    if aggregate == "resource":
        return table.reindex([tier for tier in ["High", "Low-Mid"] if tier in table.index])  # fmt: skip
    if aggregate == "language":
        return table.reindex(sorted(table.index))
    order = [(lang, ev) for lang in sorted({lang for lang, _ in table.index}) for ev in EVAL_PREFIXES]  # fmt: skip
    return table.reindex([row for row in order if row in table.index])


def format_table1_per_lang(
    scores: pd.DataFrame,
    substrings: list[str],
    labels: list[str],
    resolve_by: str = "average",
) -> str:
    runs = aggregate_paper_runs(scores, substrings, resolve_by=resolve_by)
    per_lang = runs.groupby(["group", "language"], as_index=False)["score"].mean()
    table = per_lang.pivot(index="group", columns="language", values="score").reindex(substrings)  # fmt: skip
    table["Avg"] = table[ALL_LANGS].mean(axis=1)

    latex_labels = [LATEX_LABELS.get(label, label) for label in labels]
    label_width = max(len(lbl) for lbl in latex_labels)
    lines = []
    for sub, latex_label in zip(substrings, latex_labels):
        cells = [f"{table.loc[sub, 'Avg']:.1f}"] + [f"{table.loc[sub, lang]:.1f}" for lang in ALL_LANGS]  # fmt: skip
        lines.append(f"{latex_label:<{label_width}}  & " + " & ".join(cells) + r" \\")  # fmt: skip
    lines.append(r"\bottomrule")
    return "\n".join(lines)


def format_table2_per_bench(
    scores: pd.DataFrame,
    substrings: list[str],
    labels: list[str],
    resolve_by: str = "average",
) -> str:
    runs = aggregate_paper_runs(scores, substrings, resolve_by=resolve_by)
    runs["resource"] = runs["language"].map(RESOURCE)
    by_res = runs.groupby(["group", "bench", "resource"], as_index=False)["score"].mean()  # fmt: skip
    by_avg = runs.groupby(["group", "bench"], as_index=False)["score"].mean()
    by_avg["resource"] = "Avg"
    long = pd.concat([by_res, by_avg], ignore_index=True)
    columns = [(bench, res) for bench, _ in PAPER_BENCHES for res in ["High", "Low-Mid", "Avg"]]  # fmt: skip
    table = long.pivot(index="group", columns=["bench", "resource"], values="score").reindex(substrings)  # fmt: skip
    table = table.reindex(columns=columns)

    latex_labels = [LATEX_LABELS.get(label, label) for label in labels]
    label_width = max(len(lbl) for lbl in latex_labels)
    lines = []
    for sub, latex_label in zip(substrings, latex_labels):
        cells = [f"{table.loc[sub, col]:.1f}" for col in columns]
        lines.append(f"{latex_label:<{label_width}}  & " + " & ".join(cells) + r" \\")  # fmt: skip
    lines.append(r"\bottomrule")
    return "\n".join(lines)


def format_appendix(
    scores: pd.DataFrame,
    substrings: list[str],
    labels: list[str],
    resolve_by: str = "average",
) -> str:
    """Written with the help of Claude"""
    runs = aggregate_paper_runs(scores, substrings, resolve_by=resolve_by)
    latex_labels = [LATEX_LABELS.get(label, label) for label in labels]
    label_width = max(len(latex_label) for latex_label in latex_labels)
    n_cols = 2 + len(ALL_LANGS)  # Method + Avg + one per language
    high_end = 2 + len(HIGH_LANGS)
    low_end = high_end + len(LOW_MID_LANGS)

    lines = [
        r"\toprule",
        rf" & & \multicolumn{{{len(HIGH_LANGS)}}}{{c}}{{\textbf{{High}}}} & \multicolumn{{{len(LOW_MID_LANGS)}}}{{c}}{{\textbf{{Low-Mid}}}} \\",  # fmt: skip
        rf"\cmidrule(lr){{3-{high_end}}} \cmidrule(lr){{{high_end + 1}-{low_end}}}",
        r"\textbf{Method} & \textbf{Avg} & " + " & ".join(LANG_CODE[lang] for lang in ALL_LANGS) + r" \\",  # fmt: skip
        r"\midrule",
    ]

    for bench_key, bench_name in PAPER_BENCHES:
        table = (
            runs[runs["bench"] == bench_key]
            .pivot(index="group", columns="language", values="score")
            .reindex(index=substrings, columns=ALL_LANGS)
        )
        table.insert(0, "Avg", table.mean(axis=1))
        columns = ["Avg"] + ALL_LANGS
        column_max = {column: table[column].max() for column in columns}

        lines.append(rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textit{{{bench_name}}} \citep{{{BENCH_CITATIONS[bench_key]}}}}} \\")  # fmt: skip
        lines.append(r"\midrule")
        for sub, label, latex_label in zip(substrings, labels, latex_labels):
            if label == "ours":
                lines.append(r"\rowcolor{ourrowcolor}")
            cells = []
            for column in columns:
                value = table.loc[sub, column]
                if pd.isna(value):
                    cells.append("---")
                elif value == column_max[column]:
                    macro = "best" if label == "ours" else "textbf"
                    cells.append(rf"\{macro}{{{value:.1f}}}")
                else:
                    cells.append(f"{value:.1f}")
            lines.append(f"{latex_label:<{label_width}}  & " + " & ".join(cells) + r" \\")  # fmt: skip
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join(lines)


def aggregate_paper_runs(
    scores: pd.DataFrame,
    substrings: list[str],
    resolve_by: str = "average",
) -> pd.DataFrame:
    scores = scores.copy()
    scores["group"] = scores["revision"].apply(lambda rev: max((sub for sub in substrings if sub in rev), key=len, default=None))  # fmt: skip
    scores["trial"] = scores["metadata"].apply(lambda meta: meta.get("trial_name") or "")  # fmt: skip
    scores = scores[scores["group"].notna()]

    if resolve_by == "latest":
        scores = scores.sort_values("revision").drop_duplicates(subset=["group", "language", "task", "trial"], keep="last")  # fmt: skip

    scores["weighted"] = scores["score"] * scores["n_samples"]
    runs = scores.groupby(["group", "language", "eval", "revision", "trial"], as_index=False).agg(weighted=("weighted", "sum"), n_samples=("n_samples", "sum"))  # fmt: skip
    runs["score"] = runs["weighted"] / runs["n_samples"]

    per_eval = runs.groupby(["group", "language", "eval"], as_index=False)["score"].mean()  # fmt: skip
    per_eval["bench"] = per_eval["eval"].apply(lambda e: "culturalbench" if e.startswith("culturalbench") else e)  # fmt: skip
    return per_eval.groupby(["group", "language", "bench"], as_index=False)["score"].mean()  # fmt: skip


if __name__ == "__main__":
    main()
