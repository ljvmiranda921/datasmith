import argparse
from pathlib import Path

from datasets import load_dataset

from analysis.utils import HIGH, LOW_MID
from smith.utils.dataloader import push_jsonl_to_hub, write_jsonl


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Join smith, teacher, and translate outputs by source_id into gsd-humaneval-instances (one config per language) for human annotation.")
    parser.add_argument("--languages", nargs="+", default=LOW_MID + HIGH, help="Languages to build. Defaults to all 11.")
    parser.add_argument("--owner", default="ljvmiranda921", help="HuggingFace user or org that owns the datasets.")
    parser.add_argument("--seed_repo", default="ljvmiranda921/gsd-seed-humaneval", help="Seed spine; one config per language holds the sampled source_ids.")
    parser.add_argument("--output_repo", default="ljvmiranda921/gsd-humaneval-instances", help="Destination repo; each language becomes a config.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/humaneval_instances"), help="Directory for the per-language JSONL files.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of joined instances per language.")
    parser.add_argument("--smith_model", type=str, default=None, help="Keep only smith rows from this model. None keeps all.")
    parser.add_argument("--teacher_model", type=str, default="openai/gemma3", help="Keep only teacher rows from this model.")
    parser.add_argument("--translate_model", type=str, default="openai/translategemma", help="Keep only translate rows from this model.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    for language in args.languages:
        spine = load_dataset(args.seed_repo, name=language, split="train")
        smith = index_rows_by_source_id(f"{args.owner}/gsd-smith-{language}", args.smith_model)  # fmt: skip
        teacher = index_rows_by_source_id(f"{args.owner}/gsd-teacher-{language}", args.teacher_model)  # fmt: skip
        translate = index_rows_by_source_id(f"{args.owner}/gsd-translate-{language}", args.translate_model)  # fmt: skip
        print(f"{language}: {len(spine)} sampled, smith={len(smith)} teacher={len(teacher)} translate={len(translate)}")  # fmt: skip

        rows = join_instances(spine, smith, teacher, translate, args.limit)
        print(f"\tJoined {len(rows)} instances present in all three systems")

        jsonl_path = args.output_dir / f"{language}.jsonl"
        write_jsonl(rows, jsonl_path)
        push_jsonl_to_hub(jsonl_path, args.output_repo, config_name=language)


def index_rows_by_source_id(repo_id: str, model: str | None) -> dict[str, dict]:
    dataset = load_dataset(repo_id, split="train")
    lookup: dict[str, dict] = {}
    for row in dataset:
        if model is not None and row["model"] != model:
            continue
        lookup.setdefault(row["source_id"], row)
    return lookup


def join_instances(
    spine,
    smith: dict[str, dict],
    teacher: dict[str, dict],
    translate: dict[str, dict],
    limit: int | None,
) -> list[dict]:
    rows = []
    for entry in spine:
        source_id = entry["source_id"]
        smith_row = smith.get(source_id)
        teacher_row = teacher.get(source_id)
        translate_row = translate.get(source_id)
        if smith_row is None or teacher_row is None or translate_row is None:
            continue

        rows.append(
            {
                "source_id": source_id,
                "source": entry["source"],
                "seed_prompt": entry["prompt"],
                "smith_id": smith_row["id"],
                "smith_messages": smith_row["messages"],
                "smith_agent_trace": smith_row["agent_trace"],
                "teacher_id": teacher_row["id"],
                "teacher_messages": teacher_row["messages"],
                "translate_id": translate_row["id"],
                "translate_messages": translate_row["messages"],
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


if __name__ == "__main__":
    main()
