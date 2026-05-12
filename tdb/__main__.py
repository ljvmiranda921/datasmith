import argparse
import json
import logging
import random

from datasets import load_dataset
from flask import Flask, render_template, request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

PAGE_SIZE = 10


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(prog="tdb", description="Web viewer for agent traces.")
    parser.add_argument("source", nargs="+", help="One or more sources, each a .jsonl path OR a HuggingFace dataset id. All sources are concatenated.")
    parser.add_argument("--config", default=None, help="HF dataset config name (applied to every HF source). Ignored for .jsonl sources.")
    parser.add_argument("--split", default="train", help="HF dataset split (applied to every HF source). Default: train. Ignored for .jsonl sources.")
    parser.add_argument("--field_name", default="agent_trace", help="Record field to render. Default: agent_trace.")
    parser.add_argument("--filter_model", default=None, help="Keep only records whose 'model' field equals this value.")
    parser.add_argument("--limit", type=int, default=None, help="Keep at most N records (applied after filter and shuffle).")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle records before applying --limit.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --shuffle. Default: 42.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind. Default: 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8050, help="Port to bind. Default: 8050.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    records: list[dict] = []
    for src in args.source:
        log.info(f"Loading records from {src} (config={args.config}, split={args.split})")  # fmt: skip
        rs = load_records(src, config=args.config, split=args.split)
        log.info(f"  loaded {len(rs)} record(s) from {src}")
        records.extend(rs)
    log.info(f"Total records loaded: {len(records)}")

    if args.filter_model:
        before = len(records)
        records = [r for r in records if r.get("model") == args.filter_model]
        log.info(f"Filtered to model={args.filter_model!r}: {before} -> {len(records)}")
    if args.shuffle:
        random.Random(args.seed).shuffle(records)
        log.info(f"Shuffled with seed={args.seed}")
    if args.limit is not None and len(records) > args.limit:
        log.info(f"Limited to {args.limit} (from {len(records)})")
        records = records[: args.limit]

    app = Flask(__name__)

    @app.route("/")
    def index():
        total = len(records)
        total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        try:
            page = int(request.args.get("page", 1))
        except ValueError:
            page = 1
        page = max(1, min(page, total_pages))
        start = (page - 1) * PAGE_SIZE
        end = start + PAGE_SIZE

        visible = []
        for i in range(start, min(end, total)):
            r = records[i]
            trace = r.get(args.field_name) if isinstance(r, dict) else None
            visible.append(
                {
                    "idx": i,
                    "record": r,
                    "trace": trace,
                    "trace_type": detect_trace_type(trace),
                }
            )

        return render_template(
            "page.html",
            records=visible,
            field_name=args.field_name,
            source=args.source,
            config=args.config,
            split=args.split,
            page=page,
            total_pages=total_pages,
            total=total,
        )

    app.run(host=args.host, port=args.port)


def detect_trace_type(trace) -> str:
    """Identify trace shape: 'full_trajectory', 'per_turn', or 'unknown'."""
    if not isinstance(trace, list) or not trace:
        return "unknown"
    first = trace[0]
    if not isinstance(first, dict):
        return "unknown"
    if "role" in first and "trace" in first:
        return "per_turn"
    if "type" in first:
        return "full_trajectory"
    return "unknown"


def load_records(
    source: str, config: str | None = None, split: str = "train"
) -> list[dict]:
    """Load full records (all columns preserved) from a JSONL file or HF dataset."""
    if source.endswith(".jsonl"):
        with open(source) as f:
            return [json.loads(line) for line in f]
    ds = load_dataset(source, config, split=split)
    return list(ds)


if __name__ == "__main__":
    main()
