import argparse
import asyncio
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Literal

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from smith.agent import Agent
from smith.prompts import FULL_TRAJECTORY_PROMPT, FULL_TRAJECTORY_SYSTEM_PROMPT
from smith.tools import TOOLS, execute_tool
from smith.utils.dataloader import load_seed_dataset, push_jsonl_to_hub

load_dotenv()
litellm.suppress_debug_info = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Conversation(BaseModel):
    messages: list[Message]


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
    parser.add_argument("--batch_size", type=int, default=64, help="Number of conversations per batch (flush to disk after each batch)")
    parser.add_argument("-R", "--reasoning", action="store_true", default=False, help="Set thinking or reasoning on.")
    parser.add_argument("--sequential_tool_calls", action="store_true", default=False, help="Disable parallel tool calls. Required for models that only support one tool call per turn (e.g. Llama 3.3 / 4 on Azure Foundry).")
    parser.add_argument("--min_tool_calls", type=int, default=None, help="If set, force tool_choice='required' on the first agent reply until this many tool calls have been made. If unset (default), the model decides when to call tools.")
    parser.add_argument("--max_tool_calls", type=int, default=99, help="Hard cap on tool calls during the research phase. When hit, the agent is forced to emit a final reply.")
    parser.add_argument("--max_research_seconds", type=float, default=180.0, help="Wall-clock budget (seconds) for the research phase. When elapsed, the agent is forced to emit a final reply.")
    parser.add_argument("--use_structured_response", action="store_true", default=False, help="Use the OpenAI-style response_format=json_schema constraint. NOTE: this combination (tools + response_format) crashes on llama.cpp.")
    parser.add_argument("--parse_max_retries", type=int, default=1, help="How many retries to do if the LM's output is not valid JSON.")
    parser.add_argument("--max_concurrency", type=int, default=10, help="Max concurrent conversations.")
    parser.add_argument("-o", "--output_path", type=str, default="data/conversations.jsonl", help="Output JSONL file path")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name')")
    parser.add_argument("--hf_config", type=str, default=None, help="Optional config name (subset) under the target repo, e.g. 'tagalog'. Defaults to the repo's 'default' config.")
    parser.add_argument("--append", action="store_true", default=False, help="When pushing to Hub, merge with existing rows in the target config and dedupe by 'id' (newer wins). No-op when --push_to_hub is unset.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()

    if args.use_structured_response:
        log.warning("--use_structured_response is ON: this combines `tools` with `response_format=json_schema`, which crashes llama.cpp builds. Use only against real APIs (OpenAI/Anthropic/Gemini).")  # fmt: skip
        if not litellm.supports_response_schema(model=args.model):
            log.error(f"Model '{args.model}' does not support structured output (response_format). Pick a different model.")  # fmt: skip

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
            use_structured_response=args.use_structured_response,
            parse_max_retries=args.parse_max_retries,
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
    use_structured_response: bool,
    parse_max_retries: int,
    batch_size: int,
    output_path: Path,
    sequential_tool_calls: bool = False,
    min_tool_calls: int | None = None,
    max_tool_calls: int | None = 99,
    max_research_seconds: float | None = 180.0,
):
    """Generate conversations in batches, flushing to JSONL after each batch.

    The whole conversation is synthesized in a single LM session per seed
    prompt: the LM uses tools to gather information, reasons between calls,
    and finally emits the entire dialogue as structured output.

    model (str): model name.
    language (str): the target language to generate conversations.
    seed_prompts (list[dict]): the seed prompt entries (with ``prompt`` and
        optional ``source_id``).
    max_turns (int): the upper bound on number of turns per conversation.
    max_concurrency (int): number of semaphore objects to run.
    reasoning (bool): whether the model uses reasoning.
    use_structured_response (bool): pass response_format=json_schema.
    parse_max_retries (int): how many corrective retries to attempt if the
        final reply is not valid JSON. Total attempts = 1 + parse_max_retries.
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
                    await generate_one_trajectory(
                        model=model,
                        language=language,
                        seed_prompt=entry["prompt"],
                        max_turns=max_turns,
                        reasoning=reasoning,
                        use_structured_response=use_structured_response,
                        parse_max_retries=parse_max_retries,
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
                    log.error("Failed due to exception", exc_info=r)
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


async def generate_one_trajectory(
    model: str,
    language: str,
    seed_prompt: str,
    max_turns: int = 4,
    reasoning: bool = False,
    use_structured_response: bool = False,
    parse_max_retries: int = 1,
    sequential_tool_calls: bool = False,
    min_tool_calls: int | None = None,
    max_tool_calls: int | None = 99,
    max_research_seconds: float | None = 180.0,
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
    use_structured_response (bool): if True, constrain the LM with
        ``response_format=json_schema``. If False (default), rely on the
        prompt to elicit JSON and parse with corrective retries.
    parse_max_retries (int): number of corrective retries on parse failure.
        Total attempts = 1 + parse_max_retries.
    RETURNS (dict) containing keys 'messages' (clean SFT format) and 'agent_trace' (full trace).
    """
    agent = Agent(
        model=model,
        system_prompt=FULL_TRAJECTORY_SYSTEM_PROMPT.format(language=language),
        tools=TOOLS,
        reasoning=reasoning,
        response_format=(
            CONVERSATION_RESPONSE_FORMAT if use_structured_response else None
        ),
        parallel_tool_calls=not sequential_tool_calls,
        min_tool_calls=min_tool_calls,
        max_tool_calls=max_tool_calls,
        max_research_seconds=max_research_seconds,
    )

    num_turns = random.randrange(2, max_turns + 1, 2)

    result = await agent.reply(
        FULL_TRAJECTORY_PROMPT.format(
            seed_prompt=seed_prompt,
            language=language,
            num_turns=num_turns,
        ),
        tool_executor=execute_tool,
    )

    conversation = await _parse_conversation_with_retry(
        agent, result.content, max_retries=parse_max_retries
    )
    messages = [{"role": m.role, "content": m.content} for m in conversation.messages]

    return {
        "messages": messages,
        "agent_trace": result.trace,
        "research_early_stopping": result.truncated,
    }


async def _parse_conversation_with_retry(
    agent: Agent, content: str, max_retries: int = 1
) -> Conversation:
    """Parse the LM output as a Conversation; on failure, ask up to ``max_retries``
    corrective follow-ups, each feeding back the parse error. Total attempts =
    1 + max_retries. Re-raises the last parse error if all attempts fail.
    """
    for attempt in range(max_retries + 1):
        try:
            return Conversation.model_validate_json(content)
        except (ValidationError, json.JSONDecodeError) as err:
            if attempt == max_retries:
                raise
            log.warning(f"Parse failed on attempt {attempt + 1}/{max_retries + 1} ({type(err).__name__}); retrying with corrective follow-up.")  # fmt: skip
            retry = await agent.reply(
                f"Your previous reply was not valid JSON matching the required schema. "
                f"Parse error: {err}\n\n"
                f"Reply ONLY with a single JSON object of the shape "
                f'{{"messages": [{{"role": "user"|"assistant", "content": "..."}}, ...]}} '
                f"— no prose, no markdown fences.",
                tool_executor=execute_tool,
            )
            content = retry.content


if __name__ == "__main__":
    main()
