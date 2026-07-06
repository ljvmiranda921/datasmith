import os

from datasets import load_dataset

from gradio_human_evaluation import build_app

INPUT_DATASET = os.environ.get("INPUT_DATASET", "ljvmiranda921/gsd-humaneval-instances")
OUTPUT_REPO = os.environ["OUTPUT_REPO"]
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "data/humaneval_annotations")
COMPLETION_PREFIX = os.environ["COMPLETION_PREFIX"]
LANGUAGES = os.environ["LANGUAGES"].split(",")
MIN_MINUTES = int(os.environ.get("MIN_MINUTES", "20"))
MIN_COMPARISONS = int(os.environ.get("MIN_COMPARISONS", "15"))
COMMIT_EVERY = float(os.environ.get("COMMIT_EVERY", "1.0"))
ANNOTATORS_PER_COMPARISON = int(os.environ.get("ANNOTATORS_PER_COMPARISON", "2"))
LIMIT = os.environ.get("LIMIT")

records_by_language = {}
for language in LANGUAGES:
    records = list(load_dataset(INPUT_DATASET, name=language, split="train"))
    if LIMIT:
        records = records[: int(LIMIT)]
    records_by_language[language] = records

demo = build_app(
    records_by_language=records_by_language,
    completion_prefix=COMPLETION_PREFIX,
    output_repo=OUTPUT_REPO,
    output_dir=OUTPUT_DIR,
    min_minutes=MIN_MINUTES,
    min_comparisons=MIN_COMPARISONS,
    commit_every=COMMIT_EVERY,
    annotators_per_comparison=ANNOTATORS_PER_COMPARISON,
)

if __name__ == "__main__":
    demo.launch()
