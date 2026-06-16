import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from analysis.utils import (
    PLOT_CONFIG,
    LOW_MID,
    HIGH,
    TOOL_FAMILY,
    FAMILIES,
    BLUE,
    OFFWHITE,
    DARK,
    SMALL,
)

plt.rcParams.update(PLOT_CONFIG)

GRAY = "#9c9591"
# Dots colored by the family the dialogue leaned on most; grey = used no tools.
FAMILY_FACE = {"Web": BLUE, "Linguistic": OFFWHITE, "Expert": GRAY, "None": "#dddddd"}
PLOT_ORDER = ["Web", "Linguistic", "Expert", "None"]


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Map seed prompts, colored by the tool family used.")
    parser.add_argument("--repo_id", action="append", default=None, help="A '<repo_id>::<language>' pair. Defaults to all 11.")
    parser.add_argument("--output_path", type=Path, default=Path("analysis/outputs/tool_use_prompts.pdf"))
    parser.add_argument("--cache_dir", type=Path, default=Path("analysis/outputs/prompt_cache"))
    parser.add_argument("--embed_model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--n_topics", type=int, default=8, help="LDA topic count.")
    parser.add_argument("--refresh", action="store_true", help="Recompute the embedding cache.")
    parser.add_argument("--figsize", type=float, nargs=2, default=(4, 4), metavar=("W", "H"))
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per language for quick tests.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    repo_specs = args.repo_id or [f"ljvmiranda921/gsd-smith-{lang}::{lang}" for lang in HIGH + LOW_MID]  # fmt: skip
    df = build_records(repo_specs, args.limit)

    embeddings = load_or_embed(
        df, args.cache_dir, args.embed_model, device, args.refresh
    )
    df["x"], df["y"] = PCA(n_components=2, random_state=0).fit_transform(embeddings).T
    df["topic"], labels = fit_topics(df["prompt"].tolist(), args.n_topics)

    # Cache the LDA + coordinates for inspection and reuse.
    df.to_parquet(args.cache_dir / "records.parquet")
    np.save(args.cache_dir / "embeddings.npy", embeddings)
    (args.cache_dir / "lda.json").write_text(json.dumps(labels, indent=2))

    fig, _ = plot_figure(df, labels, figsize=args.figsize)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path)
    print(f"Wrote {args.output_path}")


def build_records(repo_specs: list[str], limit: int | None) -> pd.DataFrame:
    """One row per dialogue: id, language, prompt, dominant family."""
    rows = []
    for spec in repo_specs:
        repo_id, language = spec.split("::")
        print(f"Loading {repo_id}")
        dataset = load_dataset(repo_id, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        for row in dataset:
            prompt = row["seed_prompt"]
            rid = hashlib.sha1(f"{language}\t{prompt}".encode()).hexdigest()
            rows.append({"id": rid, "language": language, "prompt": prompt, "family": get_dominant_family(row["agent_trace"])})  # fmt: skip
    return pd.DataFrame(rows)


def load_or_embed(
    df: pd.DataFrame, cache_dir: Path, model_name: str, device: str, refresh: bool
) -> np.ndarray:
    """Embed prompts, reusing cached vectors by id so reruns only embed new ones."""
    rec_path, emb_path = cache_dir / "records.parquet", cache_dir / "embeddings.npy"
    cache = {}
    if not refresh and rec_path.exists() and emb_path.exists():
        old, old_emb = pd.read_parquet(rec_path), np.load(emb_path)
        cache = {rid: old_emb[i] for i, rid in enumerate(old["id"])}

    to_embed = [(rid, prompt) for rid, prompt in zip(df["id"], df["prompt"]) if rid not in cache]  # fmt: skip
    if to_embed:
        print(f"Embedding {len(to_embed)} prompts on {device}")
        model = SentenceTransformer(model_name, device=device)
        vectors = model.encode([prompt for _, prompt in to_embed], batch_size=64, show_progress_bar=True)  # fmt: skip
        for (rid, _), vector in zip(to_embed, vectors):
            cache[rid] = vector
    return np.vstack([cache[rid] for rid in df["id"]])


def fit_topics(prompts: list[str], n_topics: int) -> tuple[np.ndarray, dict[int, str]]:
    """Fit LDA; return each prompt's top topic and each topic's top words."""
    vectorizer = CountVectorizer(stop_words="english", max_df=0.95, min_df=2)
    counts = vectorizer.fit_transform(prompts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=0)
    doc_topics = lda.fit_transform(counts)
    words = vectorizer.get_feature_names_out()
    labels = {k: ", ".join(words[i] for i in lda.components_[k].argsort()[::-1][:3]) for k in range(n_topics)}  # fmt: skip
    return doc_topics.argmax(axis=1), labels


def plot_figure(df: pd.DataFrame, labels: dict[int, str], figsize: tuple) -> tuple:
    """Scatter prompts (PCA layout), colored by family, with topic labels."""
    fig, ax = plt.subplots(figsize=figsize)
    for family in PLOT_ORDER:
        sub = df[df["family"] == family]
        ax.scatter(sub["x"], sub["y"], s=8, alpha=0.6, label=family, color=FAMILY_FACE[family], edgecolors=DARK, linewidths=0.2)  # fmt: skip

    for topic, label in labels.items():
        sub = df[df["topic"] == topic]
        ax.text(sub["x"].mean(), sub["y"].mean(), label, ha="center", va="center", fontsize=SMALL, bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))  # fmt: skip

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left")
    return fig, ax


def get_dominant_family(agent_trace: list) -> str:
    """Return the tool family with the most calls in a trajectory, or 'None'."""
    totals = {family: 0 for family in FAMILIES}
    steps = agent_trace
    if agent_trace and "role" in agent_trace[0]:
        steps = [step for turn in agent_trace for step in turn["trace"]]
    for step in steps:
        if step["type"] != "tool_call":
            continue
        family = TOOL_FAMILY.get(step["name"])
        if family:
            totals[family] += 1
    if sum(totals.values()) == 0:
        return "None"
    return max(FAMILIES, key=lambda family: totals[family])


if __name__ == "__main__":
    main()
