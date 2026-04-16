import argparse
import json
import time
from pathlib import Path

import pymupdf


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Extract text from a grammar-book PDF and build a searchable JSON index. One page per chunk. Output is saved to data/grammars/{lang}.json and can be appended to if the file already exists (useful for merging multiple books for the same language).")
    parser.add_argument("--pdf", required=True, help="Path to the grammar-book PDF to index.")
    parser.add_argument("--lang", required=True, help="ISO 639-3 language code (e.g., 'tgl', 'ceb', 'ilo'). Determines the output filename at data/grammars/{lang}.json.")
    parser.add_argument("--source", default="", help="Human-readable citation for the book (e.g., 'Tagalog Structures (Ramos, 1971)'). Stored with each chunk so the agent can attribute where a passage came from. Optional.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    t0 = time.perf_counter()
    out = build_index(args.pdf, args.lang, args.source)
    elapsed = time.perf_counter() - t0

    size_mb = out.stat().st_size / 1024 / 1024
    print(f"Built {out} ({size_mb:.1f} MB) in {elapsed:.1f}s")


def build_index(pdf_path: str, lang: str, source: str) -> Path:
    output_dir = Path("data/grammars")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{lang}.json"

    existing = []
    if output_path.exists():
        with output_path.open() as f:
            existing = json.load(f)

    doc = pymupdf.open(pdf_path)
    chunks = []
    for page in doc:
        text = page.get_text().strip()
        if not text:
            continue
        chunks.append(
            {
                "page": page.number + 1,
                "section": "",
                "text": text,
                "source": source,
            }
        )

    all_chunks = existing + chunks
    with output_path.open("w") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    return output_path


if __name__ == "__main__":
    main()
