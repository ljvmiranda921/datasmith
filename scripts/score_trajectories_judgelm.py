import argparse
import asyncio
import json
import logging
import os
import statistics
import sys
from pathlib import Path

import litellm
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

from smith.utils.dataloader import push_jsonl_to_hub

load_dotenv()
litellm.suppress_debug_info = True

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# DIMENSIONS = (
#     "evidence_groundedness",
#     "information_density",
#     "non_redundancy_efficiency",
#     "query_timing_quality",
#     "trajectory_coherence",
#     "uncertainty_handling",
# )
#
# JUDGE_SYSTEM_PROMPT = """You are an expert evaluator of research trajectories produced by a tool-using agent. The agent synthesizes multilingual instruction-tuning data: each trajectory is a sequence of reasoning, external tool calls, and tool outputs, ending in a synthesized instruction-response sample. You grade the PROCESS of the trajectory, not the final sample. In this domain, "retrieved information" means external tool outputs.
#
# Score each of the following six dimensions from 1 to 5 (5 = best), evaluating each dimension INDEPENDENTLY and based ONLY on the trajectory provided. Anchors: 1 = very poor, 2 = poor, 3 = adequate, 4 = good, 5 = excellent.
#
# 1. Evidence Groundedness - whether key claims and intermediate conclusions in the trajectory are explicitly supported by retrieved information. High = reasoning steps consistently rely on evidence obtained through tools; low = unsupported/hallucinated claims.
# 2. Information Density - usefulness of retrieved information relative to total results. High = retrievals directly contribute to solving the task; low = noisy, weakly relevant, or distracting retrievals.
# 3. Non-Redundancy Efficiency - how effectively the trajectory uses its search budget. High = avoids repeated/unnecessary queries with efficient progression; low = redundant searches or inefficient exploration.
# 4. Query Timing Quality - whether queries are issued at appropriate moments and only when needed (good timing and necessity of retrieval); low = mistimed or unnecessary retrieval.
# 5. Trajectory Coherence - global consistency of the reasoning process. High = alignment between early hypotheses, retrieved evidence, and final conclusions; low = logical drift, contradictions, or premature commitment to incorrect assumptions.
# 6. Uncertainty Handling - how the model responds to incomplete or ambiguous information. High = appropriately acknowledges uncertainty, seeks more evidence, or hedges when warranted; low = overconfident conclusions unsupported by evidence.
#
# Return a STRICT JSON object and nothing else. For each dimension provide an integer "score" (1-5) and a one-sentence "justification". Use exactly these keys: evidence_groundedness, information_density, non_redundancy_efficiency, query_timing_quality, trajectory_coherence, uncertainty_handling."""

RUBRIC: dict[str, str] = {
    "evidence_groundedness": (
        "Whether the factual claims, cultural references, and "
        "content of the synthesized dialogue are supported by "
        "information the agent actually retrieved through tools, "
        "rather than asserted from the model's priors. "
        "High = the dialogue's substantive content traces back to "
        "tool outputs, and when the agent lacked a fact it searched "
        "instead of guessing; low = key claims are unsupported, "
        "fabricated, or contradicted by the retrieved evidence."
    ),
    "research_density": (
        "The proportion of the agent's retrieved information that "
        "is relevant and useful for producing the sample. "
        "High = retrievals are on-target and directly inform the "
        "synthesis; low = noisy, off-topic, or padded with weakly "
        "relevant results that do not contribute."
    ),
    "non_redundancy_efficiency": (
        "How efficiently the trajectory uses its tool calls. "
        "High = each query adds new information and research "
        "progresses without repetition; low = duplicate or "
        "near-duplicate queries and wheel-spinning that do not "
        "advance the synthesis."
    ),
    "cultural_linguistic_localization": (
        "Whether the synthesized dialogue is authentic to the "
        "target language and culture, grounded in the agent's "
        "language and culture research. "
        "High = natural, correct target-language usage with "
        "culturally apt references localized to native speakers, "
        "backed by linguistic and cultural tool use; low = "
        "translationese, generic or Western-default framing, or "
        "language errors that betray ungrounded generation."
    ),
    "trajectory_coherence": (
        "Whether the trajectory flows logically from research to "
        "a coherent, on-spec synthesis. "
        "High = reasoning, retrieved evidence, and the final "
        "dialogue are aligned, on the seed topic, and in the "
        "target language, with a well-formed dialogue; low = "
        "logical drift, evidence and output contradictions, "
        "off-topic or wrong-language drift, or a malformed result."
    ),
}

DIMENSIONS = tuple(RUBRIC)

_RUBRIC_BLOCK = "\n".join(
    f"{i}. {name}: {description}"
    for i, (name, description) in enumerate(RUBRIC.items(), start=1)
)

JUDGE_SYSTEM_PROMPT = f"""You are an expert evaluator of research trajectories produced by a tool-using agent. The agent synthesizes multilingual instruction-tuning data: each trajectory is a sequence of reasoning, external tool calls, and tool outputs, ending in a synthesized instruction-response dialogue. You grade the PROCESS of the trajectory and how well it grounds that dialogue. In this domain, "retrieved information" means external tool outputs.

Score each of the following dimensions from 1 to 5 (5 = best), evaluating each dimension INDEPENDENTLY and based ONLY on the trajectory and synthesized dialogue provided. Anchors: 1 = very poor, 2 = poor, 3 = adequate, 4 = good, 5 = excellent.

{_RUBRIC_BLOCK}

Return a STRICT JSON object and nothing else. For each dimension provide an integer "score" (1-5) and a one-sentence "justification". Use exactly these keys: {", ".join(DIMENSIONS)}."""

JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "trajectory_scores",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                dim: {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 5},
                        "justification": {"type": "string"},
                    },
                    "required": ["score", "justification"],
                }
                for dim in DIMENSIONS
            },
            "required": list(DIMENSIONS),
        },
    },
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Score agent research trajectories with an LLM judge")
    parser.add_argument("-i", "--input_dataset", type=str, required=True, help="HuggingFace dataset of the repository containing agent traces.")
    parser.add_argument("-o", "--output_path", default="data/trajectory_scores.jsonl", help="Output JSONL path.")
    parser.add_argument("-m", "--model", type=str, required=True, help="LiteLLM model string for the judge.")
    parser.add_argument("--api_base", type=str, default=os.environ.get("OPENAI_API_BASE"), help="OpenAI-style endpoint for the judge model (e.g. a colocated vLLM server). Defaults to $OPENAI_API_BASE.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for the judge (0 for determinism).")
    parser.add_argument("--batch_size", type=int, default=64, help="Trajectories per flush to the output JSONL and per push to the Hub.")
    parser.add_argument("--max_concurrency", type=int, default=8, help="Maximum number of concurrent judge calls.")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N records (dry run).")
    parser.add_argument("--trajectory_column", type=str, default="agent_trace", help="Record field holding the list of trajectory steps.")
    parser.add_argument("--id_column", type=str, default="id", help="The ID field containing the unique ID from the input dataset. The output LM judgments carry the same field.")
    parser.add_argument("--reference_trajectories", type=str, default=None, help="Optional JSONL of reference trajectories with gold scores, injected as few-shot examples to calibrate the judge (e.g. scripts/reference_trajectories.jsonl).")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo to push to (e.g. 'username/dataset-name').")
    parser.add_argument("--append", action="store_true", default=False, help="When pushing to Hub, merge with existing rows and dedupe by id (newer wins).")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    trajectories = load_dataset(args.input_dataset, split="train")
    if args.limit is not None:
        trajectories = trajectories.select(range(args.limit))

    records = [
        {
            args.id_column: row[args.id_column],
            "seed_prompt": row["seed_prompt"],
            "language": row["language"],
            "messages": row["messages"],
            args.trajectory_column: row[args.trajectory_column],
        }
        for row in trajectories
    ]

    reference_messages = (
        build_reference_messages(args.reference_trajectories, args.trajectory_column)
        if args.reference_trajectories
        else []
    )

    asyncio.run(
        llm_judge_batch(
            records,
            model=args.model,
            api_base=args.api_base,
            temperature=args.temperature,
            batch_size=args.batch_size,
            max_concurrency=args.max_concurrency,
            id_column=args.id_column,
            trajectory_column=args.trajectory_column,
            reference_messages=reference_messages,
            output_path=Path(args.output_path),
            push_to_hub=args.push_to_hub,
            append=args.append,
        )
    )


async def llm_judge_batch(
    records: list[dict],
    *,
    model: str,
    api_base: str | None,
    temperature: float,
    batch_size: int,
    max_concurrency: int,
    id_column: str,
    trajectory_column: str,
    reference_messages: list[dict],
    output_path: Path,
    push_to_hub: str | None = None,
    append: bool = False,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrency)
    pbar = tqdm(total=len(records), desc="Scoring trajectories")
    scored = 0
    failures = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        tasks = [
            llm_judge_trajectory(
                record,
                model=model,
                api_base=api_base,
                temperature=temperature,
                semaphore=semaphore,
                id_column=id_column,
                trajectory_column=trajectory_column,
                reference_messages=reference_messages,
            )
            for record in batch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        with open(output_path, "a") as f:
            for r in results:
                if isinstance(r, Exception):
                    log.exception(f"Failed: {r}")
                    continue
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                failures += r["scores"] is None
                scored += r["scores"] is not None
        if push_to_hub:
            push_jsonl_to_hub(
                jsonl_path=output_path,
                repo_id=push_to_hub,
                config_name="default",
                append=append,
            )
        pbar.update(len(batch))
    pbar.close()
    log.info(f"Scored {scored}/{len(records)} trajectories ({failures} parse failures)")


async def llm_judge_trajectory(
    record: dict,
    *,
    model: str,
    api_base: str | None,
    temperature: float,
    semaphore: asyncio.Semaphore,
    id_column: str,
    trajectory_column: str,
    reference_messages: list[dict],
) -> dict:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        *reference_messages,
        {"role": "user", "content": build_user_message(record, trajectory_column)},
    ]

    raw = ""
    scores = None
    async with semaphore:
        for _ in range(2):
            response = await litellm.acompletion(
                model=model,
                api_base=api_base,
                messages=messages,
                response_format=JUDGE_RESPONSE_FORMAT,
                temperature=temperature,
                num_retries=4,
            )
            raw = response.choices[0].message.content
            scores = parse_scores(raw)
            if scores is not None:
                break
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. Return ONLY the JSON object matching the required schema, with no other text.",
                },
            ]

    if scores is None:
        log.error(f"Failed to parse judge output for {record[id_column]}")
        return {id_column: record[id_column], "scores": None, "overall": None, "raw_response": raw}  # fmt: skip

    overall = float(statistics.mean(scores[dim]["score"] for dim in DIMENSIONS))
    return {id_column: record[id_column], "scores": scores, "overall": overall, "raw_response": raw}  # fmt: skip


def format_trajectory(agent_trace: list[dict]) -> str:
    lines = []
    for i, step in enumerate(agent_trace, start=1):
        kind = step["type"]
        if kind == "thinking":
            lines.append(f"[{i}] THINKING: {step['content']}")
        elif kind == "text":
            lines.append(f"[{i}] ASSISTANT: {step['content']}")
        elif kind == "tool_call":
            arguments = json.dumps(step["arguments"], ensure_ascii=False, default=str)
            lines.append(f"[{i}] TOOL CALL {step['name']}({arguments})")
        elif kind == "tool_result":
            lines.append(f"[{i}] TOOL RESULT {step['name']}: {step['content']}")
    return "\n".join(lines)


def format_message(messages: list[dict]) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def build_user_message(record: dict, trajectory_column: str) -> str:
    return (
        f"Task (synthesis spec): {record['seed_prompt']}\n"
        f"Target language: {record['language']}\n\n"
        f"Trajectory:\n{format_trajectory(record[trajectory_column])}\n\n"
        f"Synthesized dialogue:\n{format_message(record['messages'])}\n\n"
        "Score the trajectory and synthesized dialogue above on each rubric "
        "dimension. Return only the JSON object."
    )


def build_reference_messages(path: str, trajectory_column: str) -> list[dict]:
    messages = []
    with open(path) as f:
        for line in f:
            reference = json.loads(line)
            messages.append({"role": "user", "content": build_user_message(reference, trajectory_column)})  # fmt: skip
            messages.append({"role": "assistant", "content": json.dumps(reference["scores"], ensure_ascii=False)})  # fmt: skip
    return messages


def parse_scores(raw: str) -> dict | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    for dim in DIMENSIONS:
        entry = data.get(dim)
        if not isinstance(entry, dict) or not isinstance(entry.get("score"), int):
            return None
    return data


if __name__ == "__main__":
    main()
