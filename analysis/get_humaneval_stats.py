import argparse
import itertools

import pandas as pd
from datasets import load_dataset


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Print human evaluation annotation statistics.")
    parser.add_argument("--input_dataset", type=str, default="ljvmiranda921/gsd-humaneval-annotations", help="HuggingFace dataset with annotation rows.")
    parser.add_argument("--exclude_annotators", nargs="*", default=["test123"], help="Annotator IDs to exclude from the report.")
    # fmt: on
    return parser.parse_args()


ASPECTS = ["naturalness", "cultural_appropriateness", "instruction_following", "coherence"]


def main():
    args = get_args()
    ds = load_dataset(args.input_dataset, split="train")
    exclude = set(args.exclude_annotators or [])

    df = pd.DataFrame(ds)
    df = df[~df["annotator_id"].isin(exclude)]
    print(f"Total rows: {len(ds)} ({len(ds) - len(df)} excluded)\n")

    print_annotator_table(df)
    print()
    print_language_summary(df)
    print()
    print_agreement(df)


def print_annotator_table(df: pd.DataFrame):
    print("## Per-Annotator Breakdown\n")
    rows = []
    for (lang, ann), group in df.groupby(["language", "annotator_id"]):
        total_hrs = group["duration_ms"].sum() / 3_600_000
        winners = group["winner_system"].value_counts()
        s = winners.get("smith", 0)
        t = winners.get("teacher", 0)
        tie = len(group) - s - t
        done = "Y" if total_hrs >= 9.5 else ""
        rows.append({
            "Annotator": ann,
            "Language": lang,
            "Comparisons": len(group),
            "Hours": round(total_hrs, 1),
            "Done": done,
            "Smith": s,
            "Teacher": t,
            "Tie": tie,
        })
    table = pd.DataFrame(rows)
    print(table.to_markdown(index=False))


def print_language_summary(df: pd.DataFrame):
    print("## Per-Language Summary\n")
    rows = []
    for lang, group in df.groupby("language"):
        winners = group["winner_system"].value_counts()
        s = winners.get("smith", 0)
        t = winners.get("teacher", 0)
        tie = len(group) - s - t
        n = len(group)
        n_ann = group["annotator_id"].nunique()
        winner = "Smith" if s > t else ("Teacher" if t > s else "Tied")
        rows.append({
            "Language": lang,
            "Comparisons": n,
            "Smith%": f"{s/n*100:.0f}%",
            "Teacher%": f"{t/n*100:.0f}%",
            "Tie%": f"{tie/n*100:.0f}%",
            "Winner": winner,
            "Annotators": n_ann,
        })
    table = pd.DataFrame(rows)
    print(table.to_markdown(index=False))


def print_agreement(df: pd.DataFrame):
    print("## Inter-Annotator Agreement\n")
    print("Agreement on 3-way collapsed scale: smith / teacher / tie.\n")

    pairs_by_lang = []
    for (lang, cid), group in df.groupby(["language", "comparison_id"]):
        if len(group) < 2:
            continue
        for (_, a), (_, b) in itertools.combinations(group.iterrows(), 2):
            overall_agree = (a["winner_system"] or "tie") == (b["winner_system"] or "tie")
            aspect_agree = {}
            for aspect in ASPECTS:
                aspect_agree[aspect] = resolve_aspect(a, aspect) == resolve_aspect(b, aspect)
            pairs_by_lang.append({"language": lang, "overall": overall_agree, **aspect_agree})

    if not pairs_by_lang:
        print("No overlapping annotations yet.\n")
        return

    pairs_df = pd.DataFrame(pairs_by_lang)

    rows = []
    for lang, group in pairs_df.groupby("language"):
        n = len(group)
        row = {"Language": lang, "Pairs": n, "Overall": f"{group['overall'].mean()*100:.0f}%"}
        for aspect in ASPECTS:
            short = {"naturalness": "Nat", "cultural_appropriateness": "Cult", "instruction_following": "Inst", "coherence": "Cohr"}
            row[short[aspect]] = f"{group[aspect].mean()*100:.0f}%"
        rows.append(row)

    n = len(pairs_df)
    totals = {"Language": "**ALL**", "Pairs": n, "Overall": f"{pairs_df['overall'].mean()*100:.0f}%"}
    for aspect in ASPECTS:
        short = {"naturalness": "Nat", "cultural_appropriateness": "Cult", "instruction_following": "Inst", "coherence": "Cohr"}
        totals[short[aspect]] = f"{pairs_df[aspect].mean()*100:.0f}%"
    rows.append(totals)

    table = pd.DataFrame(rows)
    print(table.to_markdown(index=False))


def resolve_aspect(row, aspect: str) -> str:
    val = row["aspects"][aspect]
    left = row["system_left"]
    if val in ("strong_a", "a"):
        return left
    elif val in ("strong_b", "b"):
        return "teacher" if left == "smith" else "smith"
    return "tie"


if __name__ == "__main__":
    main()
