# SPDX-License-Identifier: Apache-2.0
"""What a model call takes and returns: the `LLMClient` protocol and its data.

Messages are OpenAI-shaped dicts (`{"role": "user" | "assistant" | "tool", ...}`); the system prompt is passed apart.
An assistant message with tool calls is `{"role": "assistant", "content": text, "tool_calls": [{"id", "type":
"function", "function": {"name", "arguments": <JSON text>}}]}`; its answers are `{"role": "tool", "tool_call_id",
"content"}`. `content` is a text, or a list of text blocks when a part of it carries a cache marker (llm/messages.py).

The options of one call that the client protocol has no parameter for (`LlmCall.tool_choice`, `temperature`, ...) reach
a client through `in_flight()`: the engine sets the call (after the `before_llm` hook) while the client works on it.
Clients that do not read it ignore them; the built-in live client sends each one that is set.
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

    def wire(self) -> dict[str, Any]:
        """The call as an assistant message carries it to the provider."""
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": json.dumps(self.args, ensure_ascii=False)}}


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
    """A model's answer: text, tool calls, usage, why it stopped ("stop", "tool_calls", "length", ...) and the
    provider's reasoning text when it gave one."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "stop"
    reasoning: str | None = None

    def message(self) -> dict[str, Any]:
        """The reply as the assistant message that goes back into the conversation."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [call.wire() for call in self.tool_calls]
        return message

    def ended(self) -> str:
        """Why the answer ended, as a model call's events and outputs say it (`stop_reason`): "tool_calls" (it asks for
        tools), "max_tokens" (cut at its output tokens: still an answer) or "end"."""
        if self.tool_calls or self.stop_reason in ("tool_calls", "function_call"):
            return "tool_calls"
        if self.stop_reason in ("length", "max_tokens"):
            return "max_tokens"
        return "end"


@dataclass
class LlmCall:
    """A model call as `before_llm` / `after_llm` hooks see it. A `before_llm` hook may return a changed copy
    (another model, redacted text, ...). `node` is the agent's title, `node_id` its model id ("" from older
    generated code). `schema` is set for a structured call: a JSON Schema object.

    The options after `node_id` are an `llm_call` step's (None = not set: the agent's settings, else the defaults):
    `tool_choice` ("auto", "none", "required"), `parallel_tool_calls`, `reasoning_effort` and `temperature` are sent
    only when set; `max_tokens`, `timeout` (seconds) and `strict` win over the agent's settings; `provider_options` go
    to the call unchanged and win over everything; `system_cache` is the cache marker of the system text.

    `node` is the title of the step the call acts for, and `acting_id` its id when that is not `node_id` (a model call
    inside a frame, an activity that acts as one step: `node` / `acting_id` name the step the frame acts as, `node_id`
    the model-call step itself, the id its dry-run replies are found by). `path` is the inner step's run path inside a
    frame ("" outside inner steps)."""

    node: str
    model: str
    system: str
    messages: list[dict[str, Any]]
    tools: list[ToolSpec] | None = None
    schema: Any = None
    prompt: str | None = None
    node_id: str = ""
    tool_choice: str | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    strict: bool | None = None
    provider_options: dict[str, Any] | None = None
    system_cache: str | None = None
    acting_id: str = ""
    path: str = ""


@dataclass
class ToolRequest:
    """A tool call as the `before_tool` hook sees it (return False to block it). `node` is the title of the step the call
    acts for; `path` the inner step's run path when it is made by an inner step of a frame ("" otherwise)."""

    node: str
    name: str
    args: dict[str, Any]
    server: str | None = None
    path: str = ""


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


@dataclass
class InFlight:
    """The model call a client is working on (the `LlmCall` after the `before_llm` hook) and the reasoning text a
    structured call's client reports (`report_reasoning`)."""

    call: LlmCall
    reasoning: str | None = None


IN_FLIGHT: FrameField[InFlight | None] = FrameField("llm_call")  # a field of the Frame, set by the engine


def in_flight() -> LlmCall | None:
    """The call a client is making now (None outside the engine): its options beyond the protocol's parameters."""
    flight = IN_FLIGHT.get()
    return flight.call if flight is not None else None


def report_reasoning(text: str | None) -> None:
    """`complete_structured` returns only the answer; a live client reports the provider's reasoning text through this."""
    flight = IN_FLIGHT.get()
    if flight is not None and text:
        flight.reasoning = text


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
