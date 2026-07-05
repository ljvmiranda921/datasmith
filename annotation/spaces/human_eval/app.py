import os

from datasets import load_dataset

from gradio_human_evaluation import build_app

INPUT_DATASET = os.environ.get("INPUT_DATASET", "ljvmiranda921/gsd-humaneval-instances")
LANGUAGE = os.environ["LANGUAGE"]
OUTPUT_REPO = os.environ["OUTPUT_REPO"]
COMPLETION_CODE = os.environ["COMPLETION_CODE"]
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "data/humaneval_annotations")
MIN_MINUTES = int(os.environ.get("MIN_MINUTES", "20"))
MIN_COMPARISONS = int(os.environ.get("MIN_COMPARISONS", "15"))
COMMIT_EVERY = float(os.environ.get("COMMIT_EVERY", "1.0"))
LIMIT = os.environ.get("LIMIT")

records = list(load_dataset(INPUT_DATASET, name=LANGUAGE, split="train"))
if LIMIT:
    records = records[: int(LIMIT)]

demo = build_app(
    records=records,
    language=LANGUAGE,
    output_repo=OUTPUT_REPO,
    output_dir=OUTPUT_DIR,
    completion_code=COMPLETION_CODE,
    min_minutes=MIN_MINUTES,
    min_comparisons=MIN_COMPARISONS,
    commit_every=COMMIT_EVERY,
)

if __name__ == "__main__":
    demo.launch()
