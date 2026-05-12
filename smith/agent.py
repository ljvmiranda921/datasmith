import json
import logging
import time
from dataclasses import dataclass, field

import litellm

log = logging.getLogger(__name__)


@dataclass
class ReplyResult:
    """The result of a single agent turn."""

    content: str
    trace: list[dict] = field(default_factory=list)
    truncated: bool = False


class Agent:
    def __init__(
        self,
        model: str,
        system_prompt: str,
        tools: list[dict] | None = None,
        reasoning: bool = False,
        response_format=None,
        parallel_tool_calls: bool = True,
        min_tool_calls: int | None = None,
        max_tool_calls: int | None = 99,
        max_research_seconds: float | None = 180.0,
    ):
        self.model = model
        self.tools = tools or []
        self.reasoning = reasoning
        self.response_format = response_format
        self.parallel_tool_calls = parallel_tool_calls
        self.min_tool_calls = min_tool_calls
        self.max_tool_calls = max_tool_calls
        self.max_research_seconds = max_research_seconds
        self.messages = [{"role": "system", "content": system_prompt}]

    async def reply(self, user_message: str, tool_executor=None) -> ReplyResult:
        """Generate a reply given a user message

        If there's a tool call, execute it and loop until we get a text response.
        RETURNS (ReplyResult): contains the final text and a trace of all intermediate steps (thinking, tool calls, tool results).
        """
        is_first_reply = not any(m.get("role") == "assistant" for m in self.messages)
        self.messages.append({"role": "user", "content": user_message})
        trace = []
        tool_calls_made = 0
        start = time.monotonic()
        truncated = False

        while True:
            over_call_budget = (
                self.max_tool_calls is not None
                and tool_calls_made >= self.max_tool_calls
            )
            over_time_budget = (
                self.max_research_seconds is not None
                and (time.monotonic() - start) >= self.max_research_seconds
            )
            force_final = over_call_budget or over_time_budget
            if force_final and not truncated:
                truncated = True
                log.warning(
                    "research budget exhausted (tool_calls=%d, elapsed=%.1fs); forcing final reply",
                    tool_calls_made,
                    time.monotonic() - start,
                )

            kwargs = dict(model=self.model, messages=self.messages)
            if self.tools and not force_final:
                kwargs["tools"] = self.tools
                if not self.parallel_tool_calls:
                    kwargs["parallel_tool_calls"] = False
                if (
                    is_first_reply
                    and self.min_tool_calls is not None
                    and tool_calls_made < self.min_tool_calls
                ):
                    kwargs["tool_choice"] = "required"
            if self.reasoning:
                kwargs["reasoning_effort"] = "medium"
            if self.response_format is not None:
                kwargs["response_format"] = self.response_format

            # When things error out, just show what the error is all about...
            try:
                response = await litellm.acompletion(**kwargs)
            except Exception as e:
                log.error("acompletion failed: %r", e)
                log.error(
                    "request kwargs: %s", json.dumps(kwargs, default=str, indent=2)
                )
                body = getattr(getattr(e, "response", None), "text", None)
                if body:
                    log.error("response body: %s", body)
                raise
            choice = response.choices[0]
            msg = choice.message

            _dump = msg.model_dump()
            # Build msg_dict with only the fields the chat template expects (role, content, tool_calls).
            # Fields like reasoning_content and provider_specific_fields cause Jinja errors in llama.cpp.
            msg_dict = {"role": _dump["role"], "content": _dump.get("content") or ""}
            if _dump.get("tool_calls"):
                msg_dict["tool_calls"] = _dump["tool_calls"]

            thinking = getattr(msg, "reasoning_content", None) or msg_dict.get("reasoning_content")  # fmt: skip
            if thinking:
                trace.append({"type": "thinking", "content": thinking})

            self.messages.append(msg_dict)

            if msg.content:
                trace.append({"type": "text", "content": msg.content})

            if not msg.tool_calls:
                return ReplyResult(
                    content=msg.content, trace=trace, truncated=truncated
                )

            tool_calls_made += len(msg.tool_calls)
            for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                log.info("%s(%s)", fn_name, ", ".join(f"{k}={v!r}" for k, v in fn_args.items()))  # fmt: skip
                trace.append({"type": "tool_call", "name": fn_name, "arguments": fn_args})  # fmt: skip
                result = (
                    tool_executor(fn_name, fn_args)
                    if tool_executor
                    else f"Error: no tool executor provided for '{fn_name}'"
                )
                trace.append({"type": "tool_result", "name": fn_name, "content": str(result)})  # fmt: skip

                self.messages.append(
                    {
                        "role": "tool",
                        "name": fn_name,  # FunctionGemma requires the 'name' field
                        "tool_call_id": tool_call.id,
                        "content": str(result),
                    }
                )
