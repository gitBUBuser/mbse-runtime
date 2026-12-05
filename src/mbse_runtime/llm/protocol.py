# SPDX-License-Identifier: Apache-2.0
"""What a model call takes and returns: the `LLMClient` protocol and its data.

Messages are OpenAI-shaped dicts (`{"role": "user" | "assistant" | "tool", ...}`); the system prompt is passed apart.
An assistant message with tool calls is `{"role": "assistant", "content": text, "tool_calls": [{"id", "type":
"function", "function": {"name", "arguments": <JSON text>}}]}`; its answers are `{"role": "tool", "tool_call_id",
"content"}`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from mbse_runtime.context import FrameField
from mbse_runtime.toolspec import ToolSpec


@dataclass
class ToolCall:
    """One tool call the model asked for. `error` is set when its arguments were not valid JSON (the loop tells the model)."""

    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Usage:
    """Tokens and cost of one call (offline clients: all 0). `input_tokens` counts everything the model read, cached
    tokens included; `cached_tokens` is the part served from the provider's prompt cache."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0


@dataclass
class Reply:
    """A model's answer: text, tool calls, usage and why it stopped ("stop", "tool_calls", "length", ...)."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "stop"

    def message(self) -> dict[str, Any]:
        """The reply as the assistant message that goes back into the conversation."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.args, ensure_ascii=False)}}
                for call in self.tool_calls
            ]
        return message


@dataclass
class LlmCall:
    """A model call as `before_llm` / `after_llm` hooks see it. A `before_llm` hook may return a changed copy
    (another model, redacted text, ...). `node` is the agent's title, `node_id` its model id ("" from older
    generated code). `schema` is set for a structured call: a JSON Schema object."""

    node: str
    model: str
    system: str
    messages: list[dict[str, Any]]
    tools: list[ToolSpec] | None = None
    schema: Any = None
    prompt: str | None = None
    node_id: str = ""


@dataclass
class ToolRequest:
    """A tool call as the `before_tool` hook sees it (return False to block it)."""

    node: str
    name: str
    args: dict[str, Any]
    server: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """One model call. `node` is the agent's title, `model` the (possibly provider-less) model name from the model or
    the settings. A client raises `errors.LlmError` for an answer that is not usable (refusal, content filter,
    structured answer that does not match its schema); provider failures propagate as the provider's exceptions
    (fallbacks read them). `schema` is a JSON Schema object: one property per field, in order, with defaults.

    `prompt` is the part of the prompt an offline client echoes (instructions and request, never the data store);
    live clients ignore it. `node_id` is the agent's model id ("" from older generated code): the offline
    client finds the agent's dry-run answers by it. A client written outside this package must accept both.
    """

    async def complete(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec] | None = None,
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> Reply: ...

    async def complete_structured(
        self,
        node: str,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        prompt: str | None = None,
        node_id: str = "",
    ) -> dict[str, Any]: ...


STRUCTURED_USAGE: FrameField[Usage | None] = FrameField("structured_usage")  # a field of the Frame


def report_usage(usage: Usage) -> None:
    """`complete_structured` returns only the answer; a live client reports what the call used through this, and the
    caller (the engine) collects it for the budgets and the `llm_usage` event."""
    holder = STRUCTURED_USAGE.get()
    if holder is not None:
        holder.input_tokens += usage.input_tokens
        holder.output_tokens += usage.output_tokens
        holder.cached_tokens += usage.cached_tokens
        holder.cost += usage.cost


DRAFT_MARKER = "Draft answer (structure it into the fields):"
"""Heads the draft in a structured call's user message (`agent.user_message(draft=...)`): an agent with tools and output
pins answers its turn with tools first, then structures that draft into its fields."""
