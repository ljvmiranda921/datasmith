import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from analysis.utils import FAMILIES, ISO3, TOOL_FAMILY
from smith.utils.dataloader import is_valid_conversation

TABLE_ORDER = ["Arabic", "German", "French", "Spanish", "Japanese", "Czech", "Indonesian", "Tagalog", "Cebuano", "Swahili", "Yoruba"]  # fmt: skip
N_HIGH = 5

PER_LANGUAGE = {
    "Arabic": (66.1, 68.3), "German": (67.9, 70.2), "French": (64.0, 70.3),
    "Spanish": (72.0, 74.6), "Japanese": (71.2, 73.8), "Czech": (57.7, 66.0),
    "Indonesian": (70.9, 74.8), "Tagalog": (55.4, 64.7), "Cebuano": (45.6, 52.2),
    "Swahili": (71.3, 72.3), "Yoruba": (53.4, 60.2),
}  # fmt: skip
BENCHMARKS = {
    "Global MMLU": (53.1, 61.1),
    "Global PIQA": (80.4, 82.6),
    "CulturalBench": (58.5, 62.6),
}
CRITERIA = ["evidence_groundedness", "information_density", "research_efficiency"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Build static JSON (trajectories + charts) for the DataSmith website.")
    parser.add_argument("--smith_prefix", default="ljvmiranda921/gsd-smith-", help="Prefix for per-language trajectory datasets.")
    parser.add_argument("--judge_prefix", default="ljvmiranda921/gsd-judgelm-traj-", help="Prefix for per-language judged-score datasets.")
    parser.add_argument("--output_dir", type=Path, default=Path("docs/assets/data"), help="Where to write trajectories.json and charts.json.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trajectories = {}
    tool_use = {}
    for language in TABLE_ORDER:
        dataset = list(load_dataset(f"{args.smith_prefix}{language}", split="train"))
        trajectories[language] = select_best_trajectory(dataset)
        tool_use[language] = average_tool_calls(dataset)
        print(f"\t{language}: {len(dataset)} rows, tool-use {tool_use[language]}")

    traj_quality = load_judge_scores(args.judge_prefix)
    write_json(args.output_dir / "trajectories.json", trajectories)

    charts_path = args.output_dir / "charts.json"
    charts = build_charts(tool_use, traj_quality)
    if charts_path.exists():
        charts = {**json.load(open(charts_path)), **charts}
    write_json(charts_path, charts)


def select_best_trajectory(dataset: list) -> dict:
    best, best_key = None, None
    for row in dataset:
        messages = row.get("messages") or []
        if not is_valid_conversation(messages) or len(messages) < 6:
            continue
        calls = [step for step in (row.get("agent_trace") or []) if step.get("type") == "tool_call"]  # fmt: skip
        families = {TOOL_FAMILY.get(step.get("name")) for step in calls} - {None}
        key = (len(families), min(len(calls), 10), len(messages))
        if best_key is None or key > best_key:
            best, best_key = row, key
    row = best or dataset[0]
    return {
        "seed_prompt": row.get("seed_prompt", ""),
        "source": clean_source(row.get("source_id", "")),
        "model": row.get("model", ""),
        "agent_trace": row.get("agent_trace") or [],
        "messages": row.get("messages") or [],
    }


SOURCE_LABELS = {
    "wildchat": "WildChat",
    "flan": "FLAN v2",
    "tulu": "Tulu 3",
    "puzzle": "Puzzle",
    "persona": "Personas",
    "openthoughts": "OpenThoughts",
    "gsm8k": "GSM8K",
    "aya": "Aya",
    "dolci": "Dolci",
}


def clean_source(source_id: str) -> str:
    name = (source_id or "").split("/")[-1].lower()
    for key, pretty in SOURCE_LABELS.items():
        if key in name:
            return pretty
    return ""


def average_tool_calls(dataset: list) -> dict:
    totals = defaultdict(int)
    for row in dataset:
        for step in row.get("agent_trace") or []:
            if step.get("type") == "tool_call":
                family = TOOL_FAMILY.get(step.get("name"))
                if family:
                    totals[family] += 1
    n = len(dataset) or 1
    return {family: round(totals[family] / n, 3) for family in FAMILIES}


def load_judge_scores(judge_prefix: str) -> dict:
    scores = {}
    for language in TABLE_ORDER:
        try:
            dataset = load_dataset(f"{judge_prefix}{language}", split="train")
        except Exception as e:
            print(f"\tWarning: no judge scores for {language} ({type(e).__name__})")
            continue
        rows = [row for row in dataset if row.get("scores")]
        if not rows:
            continue
        scores[language] = {c: round(sum(r["scores"][c]["score"] for r in rows) / len(rows), 3) for c in CRITERIA}  # fmt: skip
    return scores


def build_charts(tool_use: dict, traj_quality: dict) -> dict:
    iso3 = [ISO3[language] for language in TABLE_ORDER]
    judged = [language for language in TABLE_ORDER if language in traj_quality]
    return {
        "per_language": {
            "languages": iso3,
            "base": [PER_LANGUAGE[language][0] for language in TABLE_ORDER],
            "datasmith": [PER_LANGUAGE[language][1] for language in TABLE_ORDER],
            "n_high": N_HIGH,
        },
        "benchmarks": {
            "names": list(BENCHMARKS),
            "base": [BENCHMARKS[name][0] for name in BENCHMARKS],
            "datasmith": [BENCHMARKS[name][1] for name in BENCHMARKS],
        },
        "tool_use": {
            "languages": iso3,
            "families": FAMILIES,
            "n_high": N_HIGH,
            **{family: [tool_use[language][family] for language in TABLE_ORDER] for family in FAMILIES},  # fmt: skip
        },
        "traj_quality": {
            "languages": [ISO3[language] for language in judged],
            "criteria": CRITERIA,
            **{c: [traj_quality[language][c] for language in judged] for c in CRITERIA},
        },
    }


def write_json(path: Path, data) -> None:
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
