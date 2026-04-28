import argparse
import asyncio
import json
import logging
import random
import re
from pathlib import Path

import litellm
from datasets import load_dataset
from tqdm import tqdm

from smith.agent import Agent
from smith.prompts import CLOSING_ASSISTANT_PROMPT  # noqa
from smith.prompts import (
    ASSISTANT_SYSTEM_PROMPT,
    ASSISTANT_TURN_PROMPT,
    CLOSING_USER_PROMPT,
    CONDITIONING_PROMPT,
    FOLLOWUP_PROMPT,
    REACTION_TYPES,
    USER_SYSTEM_PROMPT,
)
from smith.tools import TOOLS, execute_tool

litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Run SMITE Framework")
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
    parser.add_argument("--personalize_trace", action="store_true", default=False, help="Rewrite user-agent traces from third-person to first-person.")
    parser.add_argument("--max-concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("-o", "--output_path", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    # Do model validation early on to avoid errors in the middle of generation
    if not litellm.supports_function_calling(model=args.model):
        log.error(f"Model '{args.model}' does not support function calling.")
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
            personalize_trace=args.personalize_trace,
            batch_size=args.batch_size,
            output_path=Path(args.output_path),
        )
    )

    if args.push_to_hub:
        log.info(f"Pushing to HuggingFace Hub: {args.push_to_hub}")
        ds = load_dataset("json", data_files=str(args.output), split="train")
        ds.push_to_hub(args.push_to_hub)
        log.info(f"Pushed to https://huggingface.co/datasets/{args.push_to_hub}")


def load_seed_prompts(
    dataset_name: str,
    split: str,
    column: str,
    limit: int | None,
    shuffle: bool = False,
) -> list[str]:
    """Load seed prompts from a HuggingFace dataset or a local JSONL file."""
    if dataset_name.endswith(".jsonl"):
        with open(dataset_name) as f:
            prompts = [json.loads(line)[column] for line in f]
    else:
        ds = load_dataset(dataset_name, split=split)
        prompts = [row[column] for row in ds]

    if shuffle:
        log.info("Shuffling prompt dataset before splitting")
        random.shuffle(prompts)

    if limit:
        prompts = prompts[:limit]
    return prompts


async def generate_batch(
    model: str,
    language: str,
    seed_prompts: list[str],
    max_turns: int,
    max_concurrency: int,
    reasoning: bool,
    personalize_trace: bool,
    batch_size: int,
    output_path: Path,
):
    """Generate conversations in batches, flushing to JSONL after each batch.

    Conversations are synthesized one turn at a time: each turn is a separate
    LM call, alternating between the user-agent and the assistant-agent.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompts (list[str]): the seed prompts to generate conversations about.
    max_turns (int): the maximum number of turns per conversation.
    max_concurrency (int): number of semaphore objects to run.
    reasoning (bool): whether the model uses reasoning.
    personalize_trace (bool): rewrite user-agent traces to first-person.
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
                    await generate_multiturn(
                        model=model,
                        language=language,
                        seed_prompt=prompt,
                        max_turns=max_turns,
                        reasoning=reasoning,
                        personalize_trace=personalize_trace,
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


async def generate_multiturn(
    model: str,
    language: str,
    seed_prompt: str,
    max_turns: int = 4,
    reasoning: bool = False,
    personalize_trace: bool = False,
):
    """Generate one multi-turn conversation from a seed prompt, one turn per LM call.

    Each turn (user or assistant) is produced by a separate call to the LM.
    The conversation is built up iteratively until ``num_turns`` is reached.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompt (str): the seed prompts to generate conversations about.
    max_turns (int): the maximum number of turns per conversation.
    reasoning (bool): whether the model uses reasoning.
    personalize_trace (bool): rewrite user-agent traces to first-person.
    RETURNS (dict) containing keys 'messages' (clean SFT format) and 'agent_trace' (full trace).
    """
    user_agent = Agent(
        model=model,
        system_prompt=USER_SYSTEM_PROMPT.format(language=language),
        tools=TOOLS,
        reasoning=reasoning,
    )
    asst_agent = Agent(
        model=model,
        system_prompt=ASSISTANT_SYSTEM_PROMPT.format(language=language),
        tools=TOOLS,
        reasoning=reasoning,
    )

    # Let's just generate random num_turns, it's kinda hard to detect whether
    # the conversation has ended.
    num_turns = random.randint(2, max_turns)

    messages = []
    agent_trace = []

    # Initial user response
    result = await user_agent.reply(CONDITIONING_PROMPT.format(language=language, seed_prompt=seed_prompt), tool_executor=execute_tool)  # fmt: skip
    trace = _personalize_trace(result.trace) if personalize_trace else result.trace
    messages.append({"role": "user", "content": result.content})
    agent_trace.append({"role": "user", "trace": trace})

    # Track used reaction types so we don't repeat the same one twice in a row.
    last_reaction = None

    # Multi-turn conversation
    for _ in range(num_turns - 1):
        result = await asst_agent.reply(
            ASSISTANT_TURN_PROMPT.format(
                user_message=result.content, language=language
            ),
            tool_executor=execute_tool,
        )
        messages.append({"role": "assistant", "content": result.content})
        agent_trace.append({"role": "assistant", "trace": result.trace})

        # Sample a reaction type, avoiding the one we just used.
        choices = [r for r in REACTION_TYPES if r != last_reaction]
        reaction_type, reaction_guidance = random.choice(choices)
        last_reaction = (reaction_type, reaction_guidance)

        result = await user_agent.reply(
            FOLLOWUP_PROMPT.format(
                assistant_reply=result.content,
                reaction_type=reaction_type,
                reaction_guidance=reaction_guidance,
                language=language,
            ),
            tool_executor=execute_tool,
        )
        trace = _personalize_trace(result.trace) if personalize_trace else result.trace
        messages.append({"role": "user", "content": result.content})
        agent_trace.append({"role": "user", "trace": trace})

    # Final assistant response
    result = await asst_agent.reply(result.content, tool_executor=execute_tool)
    messages.append({"role": "assistant", "content": result.content})
    agent_trace.append({"role": "assistant", "trace": result.trace})

    # Closing exchange
    result = await user_agent.reply(CLOSING_USER_PROMPT.format(language=language), tool_executor=execute_tool)  # fmt: skip
    trace = _personalize_trace(result.trace) if personalize_trace else result.trace
    messages.append({"role": "user", "content": result.content})
    agent_trace.append({"role": "user", "trace": trace})

    result = await asst_agent.reply(result.content, tool_executor=execute_tool)
    messages.append({"role": "assistant", "content": result.content})
    agent_trace.append({"role": "assistant", "trace": result.trace})

    return {"messages": messages, "agent_trace": agent_trace}


def _personalize_trace(trace: list[dict]) -> list[dict]:
    """Apply personalize_thinking to all 'thinking' entries in a trace.

    The user-turn-writer model often reasons like "the user wants to know X".
    Since that "user" IS the persona being written, rewrite to "I want to know X"
    so the trace reads naturally as the human's own inner monologue.

    We don't really need to do this, but might be useful to normalize it now in case
    we wanna train in the future.
    """
    # Ordered list of (pattern, replacement) rules for rewriting the user agent's
    # third-person thinking ("the user wants to...") into first-person ("I want to...").
    # Longer/more specific patterns come first so they win over shorter ones.
    _PERSONALIZE_RULES = [
        (r"\bThe user's\b", "My"),
        (r"\bthe user's\b", "my"),
        (r"\bThe human's\b", "My"),
        (r"\bthe human's\b", "my"),
        (r"\bThe user is\b", "I am"),
        (r"\bthe user is\b", "I am"),
        (r"\bThe human is\b", "I am"),
        (r"\bthe human is\b", "I am"),
        (r"\bThe user wants\b", "I want"),
        (r"\bthe user wants\b", "I want"),
        (r"\bThe user needs\b", "I need"),
        (r"\bthe user needs\b", "I need"),
        (r"\bThe user hasn't\b", "I haven't"),
        (r"\bthe user hasn't\b", "I haven't"),
        (r"\bThe user\b", "I"),
        (r"\bthe user\b", "I"),
        (r"\bThe human\b", "I"),
        (r"\bthe human\b", "I"),
    ]

    for entry in trace:
        if entry.get("type") == "thinking":
            text = entry["content"]
            for pattern, replacement in _PERSONALIZE_RULES:
                text = re.sub(pattern, replacement, text)

            entry["content"] = text

    return trace


if __name__ == "__main__":
    main()
