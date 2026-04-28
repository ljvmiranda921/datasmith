import argparse
import asyncio
import json
import logging
import random
from pathlib import Path
from typing import Literal

import litellm
from datasets import load_dataset
from pydantic import BaseModel
from tqdm import tqdm

from smith.agent import Agent
from smith.generate_per_turn import load_seed_prompts
from smith.prompts import FULL_TRAJECTORY_PROMPT, FULL_TRAJECTORY_SYSTEM_PROMPT
from smith.tools import TOOLS, execute_tool

litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Conversation(BaseModel):
    messages: list[Message]


def get_args():
    parser = argparse.ArgumentParser(
        description="Run SMITH full-trajectory generator (one LM session per conversation)."
    )
    # fmt: off
    parser.add_argument("-m", "--model", required=True, help="LitelLM model string")
    parser.add_argument("--language", required=True, help="Target language for the conversation (e.g., German, French, Swahili, etc.)")
    parser.add_argument("--prompt_dataset", required=True, help="HuggingFace dataset name to source the prompts.")
    parser.add_argument("--shuffle", action="store_true", default=False, help="If set, will shuffle the prompt dataset before splitting.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--prompt_column", default="prompt", help="Column name containing the seed prompts.")
    parser.add_argument("-l", "--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--max_turns", type=int, default=10, help="Maximum number of back and forth turns per conversation.")
    parser.add_argument("--batch-size", type=int, default=64, help="Number of conversations per batch (flush to disk after each batch)")
    parser.add_argument("-R", "--reasoning", action="store_true", default=False, help="Set thinking or reasoning on.")
    parser.add_argument("--max-concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("-o", "--output_path", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    if not litellm.supports_function_calling(model=args.model):
        log.error(f"Model '{args.model}' does not support function calling.")
    if not litellm.supports_response_schema(model=args.model):
        log.error(f"Model '{args.model}' does not support structured output (response_format). Pick a different model.")  # fmt: skip
    if args.reasoning:
        model_info = litellm.get_model_info(model=args.model)
        if not model_info.get("supports_reasoning", False):
            log.error(f"Model '{args.model}' does not support reasoning. Remove --reasoning or pick a different model.")  # fmt: skip

    log.info(f"Loading seed prompts from {args.prompt_dataset} ({args.split}/{args.prompt_column})")  # fmt: skip
    seed_prompts = load_seed_prompts(args.prompt_dataset, args.split, args.prompt_column, args.limit, args.shuffle)  # fmt: skip
    log.info(f"Loaded {len(seed_prompts)} seed prompts")

    asyncio.run(
        generate_batch(
            model=args.model,
            language=args.language,
            seed_prompts=seed_prompts,
            max_turns=args.max_turns,
            max_concurrency=args.max_concurrency,
            reasoning=args.reasoning,
            batch_size=args.batch_size,
            output_path=Path(args.output_path),
        )
    )

    if args.push_to_hub:
        log.info(f"Pushing to HuggingFace Hub: {args.push_to_hub}")
        ds = load_dataset("json", data_files=str(args.output_path), split="train")
        ds.push_to_hub(args.push_to_hub)
        log.info(f"Pushed to https://huggingface.co/datasets/{args.push_to_hub}")


async def generate_batch(
    model: str,
    language: str,
    seed_prompts: list[str],
    max_turns: int,
    max_concurrency: int,
    reasoning: bool,
    batch_size: int,
    output_path: Path,
):
    """Generate conversations in batches, flushing to JSONL after each batch.

    The whole conversation is synthesized in a single LM session per seed
    prompt: the LM uses tools to gather information, reasons between calls,
    and finally emits the entire dialogue as structured output.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompts (list[str]): the seed prompts to generate conversations about.
    max_turns (int): the upper bound on number of turns per conversation.
    max_concurrency (int): number of semaphore objects to run.
    reasoning (bool): whether the model uses reasoning.
    batch_size (int): batch size for generation.
    output_path (Path): output path for saving the JSONL file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrency)
    total = len(seed_prompts)

    pbar = tqdm(total=total, desc="Generating conversations")
    for batch_start in range(0, total, batch_size):
        batch = seed_prompts[batch_start : batch_start + batch_size]

        async def _run(idx, prompt):
            async with semaphore:
                return (
                    idx,
                    prompt,
                    await generate_one_trajectory(
                        model=model,
                        language=language,
                        seed_prompt=prompt,
                        max_turns=max_turns,
                        reasoning=reasoning,
                    ),
                )

        tasks = [_run(batch_start + i, p) for i, p in enumerate(batch)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        with open(output_path, "a") as f:
            for r in results:
                if isinstance(r, Exception):
                    log.exception(f"Failed: {r}")
                    continue
                idx, prompt, conv = r
                record = {
                    "id": idx,
                    "seed_prompt": prompt,
                    "language": language,
                    "model": model,
                    "messages": conv["messages"],
                    "agent_trace": conv["agent_trace"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        pbar.update(len(batch))
    pbar.close()


async def generate_one_trajectory(
    model: str,
    language: str,
    seed_prompt: str,
    max_turns: int = 4,
    reasoning: bool = False,
):
    """Generate one full multi-turn conversation in a single LM session.

    The single agent uses tools to research the topic, reasons between calls,
    and emits the complete dialogue as a structured ``Conversation``. The
    final ``messages`` list is the parsed dialogue; ``agent_trace`` is the
    flat trace of thinking / tool_call / tool_result / final-emission entries
    from that session.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompt (str): the seed prompt to generate a conversation about.
    max_turns (int): the upper bound on number of turns per conversation.
    reasoning (bool): whether the model uses reasoning.
    RETURNS (dict) containing keys 'messages' (clean SFT format) and 'agent_trace' (full trace).
    """
    agent = Agent(
        model=model,
        system_prompt=FULL_TRAJECTORY_SYSTEM_PROMPT.format(language=language),
        tools=TOOLS,
        reasoning=reasoning,
        response_format=Conversation,
    )

    num_turns = random.randint(2, max_turns)

    result = await agent.reply(
        FULL_TRAJECTORY_PROMPT.format(
            seed_prompt=seed_prompt,
            language=language,
            num_turns=num_turns,
        ),
        tool_executor=execute_tool,
    )

    conversation = Conversation.model_validate_json(result.content)
    messages = [{"role": m.role, "content": m.content} for m in conversation.messages]

    return {"messages": messages, "agent_trace": result.trace}


if __name__ == "__main__":
    main()
