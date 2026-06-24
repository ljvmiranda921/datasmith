"""Sometimes the model outputs the wrong format, then training fails. We can clean it with this script."""

import argparse
import logging

from datasets import load_dataset

from smith.utils.dataloader import is_valid_conversation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Filter conversation datasets to keep only strictly alternating user/assistant dialogues.")
    parser.add_argument("repos", nargs="+", help="HF dataset repo ids to clean, e.g. ljvmiranda921/gsd-teacher-Tagalog.")
    parser.add_argument("--config", default="default", help="Config name (subset) within each repo.")
    parser.add_argument("--message_column", default="messages", help="Column holding the conversation (list of {role, content}).")
    parser.add_argument("--apply", action="store_true", default=False, help="Filter and re-push (overwrites the split). Without this, only report.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    for repo in args.repos:
        try:
            ds = load_dataset(repo, args.config, split="train")
        except Exception as e:
            log.warning(f"{repo}: skipped, could not load ({type(e).__name__}: {e})")
            continue

        kept = ds.filter(lambda r: is_valid_conversation(r[args.message_column]))
        dropped = len(ds) - len(kept)
        pct = len(kept) / len(ds) * 100 if len(ds) else 0.0
        log.info(f"{repo}: {len(ds)} rows -> {len(kept)} valid, {dropped} dropped ({pct:.1f}% kept)")  # fmt: skip

        if args.apply and dropped:
            kept.push_to_hub(repo, config_name=args.config)
            log.info(f"\tRe-pushed {len(kept)} clean rows to https://huggingface.co/datasets/{repo}")  # fmt: skip
        elif args.apply:
            log.info("\tNothing to drop; left as is")


if __name__ == "__main__":
    main()
