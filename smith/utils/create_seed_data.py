import argparse
import json
from pathlib import Path

import fasttext
import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

DOLCI_DOMAINS = ["Chat", "Math", "Other", "Science", "Multilingual"]
NEMOTRON_CATEGORY_MAP = {
    "chat": "Chat",
    "instruction_following": "Precise IF",
}
OUTPUT_DIR = Path("data/gsd-seed-english")
COLUMNS = ["source", "source_id", "prompt", "source_dataset", "domain"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Create a seed dataset from Dolci and Nemotron.")
    parser.add_argument("--hub_repo", type=str, default="ljvmiranda921/gsd-seed-english", help="HuggingFace repo to push to.")
    parser.add_argument("--private", action="store_true", help="Make the dataset private.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = get_fasttext_model()

    print("Loading Dolci...")
    dolci = load_dolci(langid_model=model)
    dolci_path = OUTPUT_DIR / "dolci.parquet"
    dolci.to_parquet(dolci_path)
    print(f"\t{len(dolci)} rows -> {dolci_path}")
    del dolci

    print("Loading Nemotron...")
    nemotron = load_nemotron()
    nemotron_path = OUTPUT_DIR / "nemotron.parquet"
    nemotron.to_parquet(nemotron_path)
    print(f"\t{len(nemotron)} rows -> {nemotron_path}")
    del nemotron

    print("Uploading to hub...")
    api = HfApi()
    api.create_repo(args.hub_repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUTPUT_DIR),
        repo_id=args.hub_repo,
        repo_type="dataset",
        path_in_repo="data",
    )
    print(f"Pushed to {args.hub_repo}")


def get_fasttext_model():
    model_path = hf_hub_download(
        repo_id="facebook/fasttext-language-identification", filename="model.bin"
    )
    return fasttext.load_model(model_path)


def detect_language(model, text: str) -> str:
    text = text.replace("\n", " ")[:500]
    pred = model.predict(text)
    return pred[0][0].replace("__label__", "")


def load_dolci(langid_model) -> pd.DataFrame:
    ds = load_dataset("allenai/Dolci-Instruct-SFT", split="train", streaming=True)
    filtered = ds.filter(lambda x: x["domain"] in DOLCI_DOMAINS)
    df = pd.DataFrame(tqdm(filtered, desc="Streaming Dolci"))

    df["prompt"] = df["messages"].apply(lambda m: m[0]["content"])
    df["language"] = df["prompt"].apply(lambda t: detect_language(langid_model, t))
    df = df[df["language"] == "en"].reset_index(drop=True)

    dolci = df[["id", "messages", "source_dataset", "domain"]].copy()
    dolci["source"] = "allenai/Dolci-Instruct-SFT"
    dolci["source_id"] = dolci["id"]
    dolci["prompt"] = dolci["messages"].apply(lambda m: m[0]["content"])
    return dolci[COLUMNS]


def load_nemotron() -> pd.DataFrame:
    nemo_df = load_dataset(
        "nvidia/Nemotron-Instruction-Following-Chat-v1", split="chat_if"
    ).to_pandas()

    nemotron = nemo_df.copy()
    nemotron["source"] = "nvidia/Nemotron-Instruction-Following-Chat-v1"
    nemotron["source_id"] = nemotron["uuid"]
    nemotron["prompt"] = nemotron["messages"].apply(
        lambda m: json.loads(m[1])["content"]
    )
    nemotron["source_dataset"] = "Nemotron-v1"
    nemotron["domain"] = nemotron["capability_target"].map(NEMOTRON_CATEGORY_MAP)
    return nemotron[COLUMNS]


if __name__ == "__main__":
    main()
