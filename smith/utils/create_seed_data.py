import argparse
import json

import fasttext
import pandas as pd
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm

DOLCI_DOMAINS = ["Chat", "Math", "Other", "Science", "Multilingual"]
NEMOTRON_CATEGORY_MAP = {
    "chat": "Chat",
    "instruction_following": "Precise IF",
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Create a seed dataset from Dolci and Nemotron.")
    parser.add_argument("--hub_repo", type=str, default="ljvmiranda921/gsd-seed-english", help="HuggingFace repo to push to.")
    parser.add_argument("--private", action="store_true", help="Make the dataset private.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    model = get_fasttext_model()
    print("Loading Dolci...")
    dolci = load_dolci(langid_model=model)
    print("Loading Nemotron...")
    nemotron = load_nemotron()
    combined = pd.concat([dolci, nemotron], ignore_index=True)

    print("Saving to disk...")
    ds = Dataset.from_pandas(combined)
    ds.save_to_disk("data/gsd-seed-english")

    # Free memory before upload
    del combined, dolci, nemotron

    print("Pushing to hub...")
    ds.push_to_hub(args.hub_repo, private=args.private)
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
    return dolci[["source", "source_id", "prompt", "source_dataset", "domain"]]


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
    return nemotron[["source", "source_id", "prompt", "source_dataset", "domain"]]


if __name__ == "__main__":
    main()
