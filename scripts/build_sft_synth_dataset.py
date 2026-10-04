import argparse
import logging
import random

from datasets import Dataset, concatenate_datasets, load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("datasets").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

ISO2 = {
    "Arabic": "ar",
    "Cebuano": "ceb",
    "Czech": "cs",
    "French": "fr",
    "German": "de",
    "Indonesian": "id",
    "Japanese": "ja",
    "Spanish": "es",
    "Swahili": "sw",
    "Tagalog": "tl",
    "Yoruba": "yo",
}

SOURCE_PREFIX = {
    "datasmith": "ljvmiranda921/gsd-smith-",
    "teacher": "ljvmiranda921/gsd-teacher-",
    "translate": "ljvmiranda921/gsd-translate-",
}

CONFIG_MODEL = {
    "datasmith": "moonshotai/Kimi-K2.5",
    "teacher": "moonshotai/Kimi-K2.5",
    "translate": "google/translategemma-27b-it",
}

DROP_COLUMNS = ["research_early_stopping"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Build the DataSmith SFT synthetic data release from the per-language gsd- datasets.")
    parser.add_argument("-o", "--output_repo_id", type=str, default="ljvmiranda921/DataSmith-SFT-Synth-Data", help="HuggingFace repo to push the combined dataset to.")
    parser.add_argument("-c", "--configs", nargs="*", default=list(SOURCE_PREFIX), choices=list(SOURCE_PREFIX), help="Which configs to build.")
    parser.add_argument("-l", "--languages", nargs="*", default=list(ISO2), choices=list(ISO2), help="Which languages to include per config.")
    parser.add_argument("-n", "--n_per_language", type=int, default=5000, help="Exact number of rows to keep per language per config.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the downsampling and upsampling draws.")
    parser.add_argument("--dry_run", action="store_true", help="Build and report counts without pushing to the Hub.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    for config in args.configs:
        log.info(f"Building config {config} from {SOURCE_PREFIX[config]}*")
        dataset = build_config_dataset(
            config,
            languages=args.languages,
            n_per_language=args.n_per_language,
            seed=args.seed,
        )
        log.info(f"Config {config} has {len(dataset)} rows across {len(args.languages)} languages")  # fmt: skip
        if args.dry_run:
            log.info(f"\tDry run, not pushing {config}")
            continue
        dataset.push_to_hub(args.output_repo_id, config_name=config)
        log.info(f"\tPushed to https://huggingface.co/datasets/{args.output_repo_id} (config={config})")  # fmt: skip


def build_config_dataset(
    config: str, languages: list[str], n_per_language: int, seed: int
) -> Dataset:
    subsets = []
    column_order = []
    for language in languages:
        source = load_dataset(f"{SOURCE_PREFIX[config]}{language}", split="train")
        column_order = [c for c in source.column_names if c not in DROP_COLUMNS]
        resampled = resample_to_size(source, n_per_language, seed)
        subsets.append(overwrite_metadata_columns(resampled, language, config))
        duplicated = max(0, n_per_language - len(source))
        log.info(f"\t{language}: {len(source)} -> {len(resampled)} rows ({duplicated} duplicated)")  # fmt: skip
    return concatenate_datasets(subsets).select_columns(column_order)


def resample_to_size(dataset: Dataset, n: int, seed: int) -> Dataset:
    rng = random.Random(seed)
    if len(dataset) >= n:
        return dataset.select(rng.sample(range(len(dataset)), n))
    shortfall = n - len(dataset)
    return dataset.select(
        list(range(len(dataset))) + rng.choices(range(len(dataset)), k=shortfall)
    )


def overwrite_metadata_columns(dataset: Dataset, language: str, config: str) -> Dataset:
    dropped = dataset.remove_columns(
        [c for c in DROP_COLUMNS + ["language", "model"] if c in dataset.column_names]
    )
    return dropped.add_column("language", [ISO2[language]] * len(dropped)).add_column("model", [CONFIG_MODEL[config]] * len(dropped))  # fmt: skip


if __name__ == "__main__":
    main()
