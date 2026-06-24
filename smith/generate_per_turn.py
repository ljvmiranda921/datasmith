import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
from pathlib import Path

import litellm
from dotenv import load_dotenv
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
from smith.utils.dataloader import load_seed_dataset, push_jsonl_to_hub

load_dotenv()
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Run Smith Framework", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-m", "--model", required=True, help="LitelLM model string")
    parser.add_argument("--language", required=True, help="Target language for the conversation (e.g., German, French, Swahili, etc.)")
    parser.add_argument("--prompt_dataset", required=True, help="HuggingFace dataset name to source the prompts.")
    parser.add_argument("--shuffle", action="store_true", default=False, help="If set, will shuffle the prompt dataset before splitting.")
    parser.add_argument("--split", default="train", help="Dataset split to use.")
    parser.add_argument("--prompt_column", default="prompt", help="Column name containing the seed prompts.")
    parser.add_argument("-l", "--limit", type=int, default=None, help="Maximum number of prompts to use.")
    parser.add_argument("--max_turns", type=int, default=10, help="Maximum number of back and forth turns per conversation.")
    parser.add_argument("--batch_size", type=int, default=64, help="Number of conversations per batch (flush to disk after each batch)")
    parser.add_argument("-R", "--reasoning", action="store_true", default=False, help="Set thinking or reasoning on.")
    parser.add_argument("--sequential_tool_calls", action="store_true", default=False, help="Disable parallel tool calls. Required for models that only support one tool call per turn (e.g. Llama 3.3 / 4 on Azure Foundry).")
    parser.add_argument("--min_tool_calls", type=int, default=None, help="If set, force tool_choice='required' on the first agent reply until this many tool calls have been made. If unset (default), the model decides when to call tools.")
    parser.add_argument("--max_tool_calls", type=int, default=99, help="Hard cap on tool calls per agent reply during the research phase. When hit, the agent is forced to emit a final reply. Default: 99.")
    parser.add_argument("--max_research_seconds", type=float, default=180.0, help="Wall-clock budget (seconds) per agent reply for the research phase. When elapsed, the agent is forced to emit a final reply. Default: 180.0 (3 minutes).")
    parser.add_argument("--personalize_trace", action="store_true", default=False, help="Rewrite user-agent traces from third-person to first-person.")
    parser.add_argument("--max_concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("-o", "--output_path", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    parser.add_argument("--append", action="store_true", default=False, help="When pushing to Hub, merge with existing rows in the target config and dedupe by 'id' (newer wins). No-op when --push_to_hub is unset.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    log.info(f"Loading seed prompts from {args.prompt_dataset} ({args.split}/{args.prompt_column})")  # fmt: skip
    seed_prompts = load_seed_dataset(
        args.prompt_dataset,
        split=args.split,
        column=args.prompt_column,
        limit=args.limit,
        shuffle=args.shuffle,
    )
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
            sequential_tool_calls=args.sequential_tool_calls,
            min_tool_calls=args.min_tool_calls,
            max_tool_calls=args.max_tool_calls,
            max_research_seconds=args.max_research_seconds,
        )
    )

    if args.push_to_hub:
        push_jsonl_to_hub(
            jsonl_path=Path(args.output_path),
            repo_id=args.push_to_hub,
            config_name=args.hf_config or "default",
            append=args.append,
        )


async def generate_batch(
    model: str,
    language: str,
    seed_prompts: list[dict],
    max_turns: int,
    max_concurrency: int,
    reasoning: bool,
    personalize_trace: bool,
    batch_size: int,
    output_path: Path,
    sequential_tool_calls: bool = False,
    min_tool_calls: int | None = None,
    max_tool_calls: int | None = 99,
    max_research_seconds: float | None = 180.0,
):
    """Generate conversations in batches, flushing to JSONL after each batch.

    Conversations are synthesized one turn at a time: each turn is a separate
    LM call, alternating between the user-agent and the assistant-agent.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompts (list[dict]): the seed prompt entries (with ``prompt`` and
        optional ``source_id``).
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

        async def _run(entry):
            async with semaphore:
                return (
                    entry,
                    await generate_multiturn(
                        model=model,
                        language=language,
                        seed_prompt=entry["prompt"],
                        max_turns=max_turns,
                        reasoning=reasoning,
                        personalize_trace=personalize_trace,
                        sequential_tool_calls=sequential_tool_calls,
                        min_tool_calls=min_tool_calls,
                        max_tool_calls=max_tool_calls,
                        max_research_seconds=max_research_seconds,
                    ),
                )

        tasks = [_run(e) for e in batch]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        with open(output_path, "a") as f:
            for r in results:
                if isinstance(r, Exception):
                    log.exception(f"Failed: {r}")
                    continue
                entry, conv = r
                record = {
                    "id": hashlib.sha256(
                        f"{entry['prompt']}|{model}".encode()
                    ).hexdigest(),
                    "seed_prompt": entry["prompt"],
                    "language": language,
                    "model": model,
                    "messages": conv["messages"],
                    "agent_trace": conv["agent_trace"],
                    "research_early_stopping": conv["research_early_stopping"],
                }
                if "source_id" in entry:
                    record["source_id"] = entry["source_id"]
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
    sequential_tool_calls: bool = False,
    min_tool_calls: int | None = None,
    max_tool_calls: int | None = 99,
    max_research_seconds: float | None = 180.0,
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
        parallel_tool_calls=not sequential_tool_calls,
        min_tool_calls=min_tool_calls,
        max_tool_calls=max_tool_calls,
        max_research_seconds=max_research_seconds,
    )
    asst_agent = Agent(
        model=model,
        system_prompt=ASSISTANT_SYSTEM_PROMPT.format(language=language),
        tools=TOOLS,
        reasoning=reasoning,
        parallel_tool_calls=not sequential_tool_calls,
        min_tool_calls=min_tool_calls,
        max_tool_calls=max_tool_calls,
        max_research_seconds=max_research_seconds,
    )

    # Let's just generate random num_turns, it's kinda hard to detect whether
    # the conversation has ended.
    num_turns = random.randrange(2, max_turns + 1, 2)

    messages = []
    agent_trace = []
    research_early_stopping = False

    # Initial user response
    result = await user_agent.reply(CONDITIONING_PROMPT.format(language=language, seed_prompt=seed_prompt), tool_executor=execute_tool)  # fmt: skip
    research_early_stopping |= result.truncated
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
        research_early_stopping |= result.truncated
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
        research_early_stopping |= result.truncated
        trace = _personalize_trace(result.trace) if personalize_trace else result.trace
        messages.append({"role": "user", "content": result.content})
        agent_trace.append({"role": "user", "trace": trace})

    # Final assistant response
    result = await asst_agent.reply(result.content, tool_executor=execute_tool)
    research_early_stopping |= result.truncated
    messages.append({"role": "assistant", "content": result.content})
    agent_trace.append({"role": "assistant", "trace": result.trace})

    # Closing exchange
    result = await user_agent.reply(CLOSING_USER_PROMPT.format(language=language), tool_executor=execute_tool)  # fmt: skip
    research_early_stopping |= result.truncated
    trace = _personalize_trace(result.trace) if personalize_trace else result.trace
    messages.append({"role": "user", "content": result.content})
    agent_trace.append({"role": "user", "trace": trace})

    result = await asst_agent.reply(result.content, tool_executor=execute_tool)
    research_early_stopping |= result.truncated
    messages.append({"role": "assistant", "content": result.content})
    agent_trace.append({"role": "assistant", "trace": result.trace})

    return {
        "messages": messages,
        "agent_trace": agent_trace,
        "research_early_stopping": research_early_stopping,
    }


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
