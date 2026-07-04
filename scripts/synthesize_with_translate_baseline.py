import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path

import litellm
from dotenv import load_dotenv
from tqdm import tqdm

from smith.utils.dataloader import load_seed_dataset, push_jsonl_to_hub

load_dotenv()
litellm.suppress_debug_info = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Perform synthetic data generation using translate-test (translate from English to target language and answer in target).")
    parser.add_argument("-i", "--seed_dataset", required=True, help="HuggingFace dataset name to source the messages.")
    parser.add_argument("--input_config", type=str, default=None, help="Optional config name (subset) of the seed dataset to load, e.g. 'Yoruba'.")
    parser.add_argument("-o", "--output_path", default="data/translate.jsonl", help="Output JSONL path.")
    parser.add_argument("-m", "--model", required=True, help="LiteLLM model string for the translation model.")
    parser.add_argument("--api_base", default=os.environ.get("SMITH_TRANSLATION_API_BASE"), help="OpenAI-style endpoint for the translation model. Defaults to $SMITH_TRANSLATION_API_BASE.")
    parser.add_argument("-l", "--target_language", required=True, help="Target language for the conversation (ISO-2 code, e.g. 'tl').")
    parser.add_argument("--message_column", default="message", type=str, help="Column name containing the messages in ChatML format.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--batch_size", type=int, default=64, help="Conversations per flush to the output JSONL.")
    parser.add_argument("--max_concurrency", type=int, default=32, help="Max concurrent translation requests to the endpoint.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    parser.add_argument("--append", action="store_true", default=False, help="When pushing to Hub, merge with existing rows and dedupe by 'id'.")
    parser.add_argument("--shuffle", action="store_true", default=False, help="If set, will shuffle the prompt dataset before splitting.")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    messages = load_seed_dataset(
        dataset_name=args.seed_dataset,
        split=args.split,
        column=args.message_column,
        shuffle=args.shuffle,
        limit=args.limit,
        return_full_messages=True,
        config=args.input_config,
    )

    asyncio.run(
        translate_batch(
            messages,
            args.target_language,
            model=args.model,
            api_base=args.api_base,
            max_concurrency=args.max_concurrency,
            batch_size=args.batch_size,
            output_path=Path(args.output_path),
            push_to_hub=args.push_to_hub,
            hf_config=args.hf_config,
            append=args.append,
        )
    )


async def translate_batch(
    messages: list[dict],
    target_lang: str,
    *,
    model: str,
    api_base: str,
    max_concurrency: int,
    batch_size: int,
    output_path: Path,
    push_to_hub: str | None = None,
    hf_config: str | None = None,
    append: bool = False,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrency)
    pbar = tqdm(total=len(messages), desc="Translating")
    for start in range(0, len(messages), batch_size):
        batch = messages[start : start + batch_size]
        tasks = [
            translate_conversation(
                example["message"],
                target_lang,
                model=model,
                api_base=api_base,
                semaphore=semaphore,
            )
            for example in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        with open(output_path, "a") as f:
            for orig_example, translated in zip(batch, results):
                if isinstance(translated, Exception):
                    log.exception(f"Failed: {translated}")
                    continue
                record = {
                    "id": hashlib.sha256(f"{orig_example['source_id']}|{model}|{target_lang}".encode()).hexdigest(),  # fmt: skip
                    "source": orig_example["source"],
                    "source_id": orig_example["source_id"],
                    "language": target_lang,
                    "model": model,
                    "messages": translated,
                    "english_messages": orig_example["message"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if push_to_hub:
            push_jsonl_to_hub(
                jsonl_path=output_path,
                repo_id=push_to_hub,
                config_name=hf_config or "default",
                append=append,
            )
        pbar.update(len(batch))
    pbar.close()


async def translate_conversation(message, target_lang: str, **kwargs) -> list[dict]:
    """Translate a full conversation: [{"role": "user", "content": ...}]"""
    translated = await asyncio.gather(
        *(translate_text(turn["content"], target_lang, **kwargs) for turn in message)
    )
    return [
        {"role": turn["role"], "content": translated}
        for turn, translated in zip(message, translated)
    ]


async def translate_text(
    text: str,
    target_lang: str,
    *,
    model: str,
    api_base: str,
    source_lang: str = "en",
    semaphore: asyncio.Semaphore,
) -> str:
    """Translate a single text."""
    prompt = f"<<<source>>>{source_lang}<<<target>>>{target_lang}<<<text>>>{text}"
    async with semaphore:
        resp = await litellm.acompletion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            api_base=api_base,
        )
    return resp.choices[0].message.content.strip()


if __name__ == "__main__":
    main()
