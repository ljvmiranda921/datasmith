import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Literal

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from smith.utils.dataloader import (
    is_valid_conversation,
    load_seed_dataset,
    push_jsonl_to_hub,
)

load_dotenv()
litellm.suppress_debug_info = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Conversation(BaseModel):
    messages: list[Message]


# OpenAI-style json_schema constraint passed as response_format. 
CONVERSATION_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "Conversation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "role": {"type": "string", "enum": ["user", "assistant"]},
                            "content": {"type": "string"},
                        },
                        "required": ["role", "content"],
                    },
                }
            },
            "required": ["messages"],
        },
    },
}


TEACHER_SYSTEM_PROMPT = """You are a synthetic-data author. Your job is to produce \
ONE realistic multi-turn chat dialogue between a curious human and an AI assistant, \
written entirely in {language}.

LANGUAGE (non-negotiable):
- The dialogue messages MUST be ENTIRELY in {language}. Every word of every turn is \
in {language} — no English, not even greetings, transitions, fillers, or loanwords \
that have a natural {language} equivalent.
- Translate or transliterate proper nouns and technical terms as a native {language} \
speaker naturally would.

CULTURAL GROUNDING:
- The human in the dialogue is a native {language} speaker who lives where {language} \
is spoken. Their references, examples, and interests reflect the culture, geography, \
sports, food, politics, celebrities, and daily life of {language} speakers — not \
generic Western/American defaults.
- If the seed topic has a generic or Western framing, localize it naturally when it \
makes sense.

DIALOGUE SHAPE:
- Strict alternation: user, assistant, user, assistant, ... starting with the user.
- The user turns are short (1-3 sentences), natural chat-style messages. The human \
SEEKS information, REACTS to the assistant's answers, or PUSHES BACK on claims. The \
human NEVER offers help, NEVER provides answers, NEVER summarizes.
- Vary the user's reactions across turns (follow-up question, clarification request, \
pushback on a claim, counter-view, personal observation, request for an example, or \
a shift to a related subtopic).
- The assistant turns ANSWER the user's questions with real, substantive, accurate \
information. Do not deflect, do not just suggest resources, do not respond with only \
links. Keep replies focused and concise.

OUTPUT FORMAT (strict):
- Your reply MUST be a single JSON object and NOTHING else — no prose, no commentary, \
no markdown code fences.
- The JSON object MUST match exactly this shape:
  {{
    "messages": [
      {{"role": "user", "content": "<text in {language}>"}},
      {{"role": "assistant", "content": "<text in {language}>"}},
      ...
    ]
  }}
- Allowed values for "role" are "user" and "assistant" only.
- Messages MUST strictly alternate, starting with "user".
- The "content" of every message is a non-empty string in {language}."""


TEACHER_PROMPT = """Seed topic for the dialogue (use this ONLY as inspiration for what \
the human is curious about — do NOT copy or echo it verbatim into any message):

{seed_prompt}

Generate a complete dialogue with EXACTLY {num_turns} messages total (alternating \
user/assistant, starting with the user). The dialogue must be entirely in {language}.

The FIRST user turn must be a fresh, natural chat-style question in {language}, written \
from the human's point of view — short (1-3 sentences), localized to a native \
{language} speaker's culture and references where it makes sense. It must NOT be a \
translation, paraphrase, or recitation of the seed prompt above.

REMINDER: your reply MUST be a single JSON object with a top-level "messages" array, \
exactly {num_turns} entries long, alternating user/assistant. No prose, no markdown \
fences, no preamble — just the JSON."""


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Teacher baseline: prompt a model (e.g. an Azure Foundry deployment) via litellm to author a full multi-turn conversation per seed prompt, constrained to structured output.")
    parser.add_argument("-i", "--seed_dataset", required=True, help="HuggingFace dataset name (or .jsonl) to source the seed prompts.")
    parser.add_argument("--input_config", type=str, default=None, help="Optional config name (subset) of the seed dataset to load, e.g. 'Yoruba'.")
    parser.add_argument("-o", "--output_path", default="data/teacher.jsonl", help="Output JSONL path.")
    parser.add_argument("-m", "--model", required=True, help="LiteLLM model string for the teacher model (e.g. an Azure Foundry deployment).")
    parser.add_argument("--api_base", default=os.environ.get("OPENAI_API_BASE"), help="OpenAI-style endpoint for the teacher model. Defaults to $OPENAI_API_BASE.")
    parser.add_argument("-l", "--language", required=True, help="Target language for the conversation (e.g. 'Tagalog').")
    parser.add_argument("--prompt_column", default="prompt", help="Column name containing the seed prompts.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--max_turns", type=int, default=10, help="Upper bound on the number of turns per conversation.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for the teacher model.")
    parser.add_argument("--batch_size", type=int, default=64, help="Conversations per flush to the output JSONL.")
    parser.add_argument("--max_concurrency", type=int, default=32, help="Max concurrent generation requests to the endpoint.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name').")
    parser.add_argument("--append", action="store_true", default=False, help="When pushing to Hub, merge with existing rows and dedupe by 'id'.")
    parser.add_argument("--shuffle", action="store_true", default=False, help="Shuffle the seed dataset (random subset when --limit is set).")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    if not litellm.supports_response_schema(model=args.model):
        log.warning(f"Model '{args.model}' may not support structured output (response_format); replies that don't match the schema will be dropped by the filter.")  # fmt: skip

    log.info(f"Loading seed prompts from {args.seed_dataset} ({args.split}/{args.prompt_column})")  # fmt: skip
    seed_prompts = load_seed_dataset(
        args.seed_dataset,
        split=args.split,
        column=args.prompt_column,
        limit=args.limit,
        shuffle=args.shuffle,
        config=args.input_config,
    )
    log.info(f"Loaded {len(seed_prompts)} seed prompts")

    asyncio.run(
        generate_batch(
            seed_prompts,
            model=args.model,
            api_base=args.api_base,
            language=args.language,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_concurrency=args.max_concurrency,
            batch_size=args.batch_size,
            output_path=Path(args.output_path),
            push_to_hub=args.push_to_hub,
            hf_config=args.hf_config,
            append=args.append,
        )
    )


async def generate_batch(
    seed_prompts: list[dict],
    *,
    model: str,
    api_base: str,
    language: str,
    max_turns: int,
    temperature: float,
    max_concurrency: int,
    batch_size: int,
    output_path: Path,
    push_to_hub: str | None = None,
    hf_config: str | None = None,
    append: bool = False,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrency)
    pbar = tqdm(total=len(seed_prompts), desc="Generating conversations")
    kept = 0
    for start in range(0, len(seed_prompts), batch_size):
        batch = seed_prompts[start : start + batch_size]
        tasks = [
            generate_conversation(
                entry,
                model=model,
                api_base=api_base,
                language=language,
                max_turns=max_turns,
                temperature=temperature,
                semaphore=semaphore,
            )
            for entry in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        with open(output_path, "a") as f:
            for r in results:
                if isinstance(r, Exception):
                    log.exception(f"Failed: {r}")
                    continue
                entry, messages = r
                if messages is None:
                    continue  # dropped by the structure filter
                record = {
                    "id": hashlib.sha256(f"{entry['prompt']}|{model}|{language}".encode()).hexdigest(),  # fmt: skip
                    "seed_prompt": entry["prompt"],
                    "language": language,
                    "model": model,
                    "messages": messages,
                }
                if "source_id" in entry:
                    record["source_id"] = entry["source_id"]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
        if push_to_hub:
            push_jsonl_to_hub(
                jsonl_path=output_path,
                repo_id=push_to_hub,
                config_name=hf_config or "default",
                append=append,
            )
        pbar.update(len(batch))
    pbar.close()
    log.info(f"Kept {kept}/{len(seed_prompts)} conversations after the structure filter")  # fmt: skip


async def generate_conversation(
    entry: dict,
    *,
    model: str,
    api_base: str,
    language: str,
    max_turns: int,
    temperature: float,
    semaphore: asyncio.Semaphore,
) -> tuple[dict, list[dict] | None]:
    """Ask the teacher to author one conversation from the seed prompt.

    Returns the seed entry paired with the parsed messages, or None when the
    reply does not match the Conversation schema (filtered out downstream).
    """
    num_turns = random.randrange(2, max_turns + 1, 2)
    async with semaphore:
        resp = await litellm.acompletion(
            model=model,
            api_base=api_base,
            messages=[
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT.format(language=language)},  # fmt: skip
                {"role": "user", "content": TEACHER_PROMPT.format(seed_prompt=entry["prompt"], language=language, num_turns=num_turns)},  # fmt: skip
            ],
            response_format=CONVERSATION_RESPONSE_FORMAT,
            temperature=temperature,
        )
    return entry, parse_conversation(resp.choices[0].message.content)


def parse_conversation(content: str) -> list[dict] | None:
    """Structure filter: parse the reply into messages, or None if it's malformed.

    Pydantic enforces the [{"role", "content"}, ...] shape, but not the order;
    on top of that we require a clean alternating dialogue (is_valid_conversation).
    Anything that fails is rejected so it can be thrown away.
    """
    try:
        conversation = Conversation.model_validate_json(content)
    except (ValidationError, json.JSONDecodeError):
        return None
    messages = [{"role": m.role, "content": m.content} for m in conversation.messages]
    return messages if is_valid_conversation(messages) else None


if __name__ == "__main__":
    main()
