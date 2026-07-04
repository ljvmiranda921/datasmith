import argparse
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from analysis.utils import HIGH, LOW_MID
from smith.utils.dataloader import write_jsonl

SYSTEMS = ["smith", "teacher", "translate"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Check for overlapping seed instances (by source_id) across the gsd-{smith,teacher,translate} datasets, per language.")
    parser.add_argument("--languages", nargs="+", default=LOW_MID + HIGH, help="Languages to check. Defaults to all 11.")
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, help="Dataset systems / data generation methods to compare.")
    parser.add_argument("--owner", default="ljvmiranda921", help="HuggingFace user or org that owns the datasets.")
    parser.add_argument("--output_path", type=Path, default=None, help="Optional JSONL to write the overlapping source_ids to.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    records = []
    for language in args.languages:
        source_ids = collect_source_ids_by_system(args.owner, args.systems, language)
        records.extend(report_language_overlap(language, source_ids))

    shared_by_all = sum(1 for r in records if len(r["systems"]) == len(args.systems))
    print(f"Found {len(records)} overlapping source_ids ({shared_by_all} shared by all {len(args.systems)} systems)")  # fmt: skip

    if args.output_path:
        write_jsonl(records, args.output_path)


def collect_source_ids_by_system(
    owner: str, systems: list[str], language: str
) -> dict[str, set[str]]:
    source_ids = {}
    for system in systems:
        repo_id = f"{owner}/gsd-{system}-{language}"
        dataset = load_dataset(repo_id, split="train")
        source_ids[system] = set(dataset["source_id"])
        print(f"\t{repo_id}: {len(dataset)} rows, {len(source_ids[system])} unique source_ids")  # fmt: skip
    return source_ids


def report_language_overlap(
    language: str, source_ids: dict[str, set[str]]
) -> list[dict]:
    overlaps = find_overlapping_source_ids(source_ids)

    counts: dict[tuple, int] = defaultdict(int)
    for systems in overlaps.values():
        counts[tuple(systems)] += 1

    shared_by_all = set.intersection(*source_ids.values())
    print(f"{language}: {len(overlaps)} source_ids in more than one system, {len(shared_by_all)} in all {len(source_ids)}")  # fmt: skip
    for combo, count in sorted(counts.items()):
        print(f"\t{' + '.join(combo)}: {count}")

    return [
        {"language": language, "systems": list(systems), "source_id": source_id}
        for source_id, systems in sorted(overlaps.items())
    ]


def find_overlapping_source_ids(
    source_ids: dict[str, set[str]],
) -> dict[str, tuple[str, ...]]:
    membership: dict[str, list[str]] = defaultdict(list)
    for system, ids in source_ids.items():
        for source_id in ids:
            membership[source_id].append(system)
    return {
        source_id: tuple(systems)
        for source_id, systems in membership.items()
        if len(systems) > 1
    }


if __name__ == "__main__":
    main()
