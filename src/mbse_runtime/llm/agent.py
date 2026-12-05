# SPDX-License-Identifier: Apache-2.0
"""The agent helpers generated code calls: one agent turn, with tools, or filling a schema. All async, all through the
running step's runtime (`context.runtime()`) and its client. The messages are built like this: the agent's
instructions as `system`, one user message of the request, the data store as JSON and the text after it."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures
from mbse_runtime.llm import engine
from mbse_runtime.llm.gate import tool_gate
from mbse_runtime.llm.protocol import DRAFT_MARKER, ToolRequest
from mbse_runtime.toolspec import ToolSpec

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


def user_message(state: Any, request: str, after: str = "", draft: str = "") -> str:
    """The user message of an agent turn, in context order: the text before its data, the data it was handed (None = no
    data), the text after, and the draft a structured turn fills in."""
    data = "" if state is None else "Data store:\n" + json.dumps(state, indent=2, default=str)
    parts = (request, data, after, DRAFT_MARKER + "\n" + draft if draft else "")
    return "\n\n".join(part for part in parts if part) or "(no input)"


def _prompt(system_prompt: str, request: str, after: str) -> str:
    """What an offline client echoes: the instructions and the request, never the data."""
    return "\n\n".join(part for part in (system_prompt, request, after) if part)


# Every helper takes the agent's title first (`node_name`: messages, events, the echo, hooks) and, from the IR's agent
# handler, its node id (`node_id`: its models, fallbacks and dry-run answers) and the parts of
# its context by source (`parts`: the `llm_usage` event's `context`). Older generated code passes neither:
# the title then keys the tables, as it did.


async def call_llm(
    node_name: str,
    system_prompt: str,
    state: Any,
    request: str = "",
    after: str = "",
    *,
    node_id: str | None = None,
    parts: Sequence[Mapping[str, str]] | None = None,
) -> str:
    messages = [{"role": "user", "content": user_message(state, request, after)}]
    reply = await engine.invoke(
        context.runtime(), node_name, system_prompt, messages, prompt=_prompt(system_prompt, request, after), node_id=node_id, parts=parts
    )
    return reply.text


async def call_llm_structured(
    node_name: str,
    system_prompt: str,
    state: Any,
    schema: Mapping[str, Any],
    request: str = "",
    after: str = "",
    draft: str = "",
    *,
    node_id: str | None = None,
    parts: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Runs one agent turn that fills the fields of `schema` (a JSON Schema object, one property per output pin)
    and returns them as a dict."""
    messages = [{"role": "user", "content": user_message(state, request, after, draft)}]
    return await engine.invoke(
        context.runtime(),
        node_name,
        system_prompt,
        messages,
        schema=schema,
        prompt=_prompt(system_prompt, request, after),
        node_id=node_id,
        parts=_with_draft(parts, draft),
    )


def _with_draft(parts: Sequence[Mapping[str, str]] | None, draft: str) -> Sequence[Mapping[str, str]] | None:
    if parts is None or not draft:
        return parts
    return [*parts, {"role": "user", "source": "draft", "text": DRAFT_MARKER + "\n" + draft}]


async def call_llm_with_tools(
    node_name: str,
    system_prompt: str,
    state: Any,
    tools: list[ToolSpec],
    request: str = "",
    after: str = "",
    *,
    node_id: str | None = None,
    parts: Sequence[Mapping[str, str]] | None = None,
) -> str:
    """Runs one agent turn with tools, executing tool calls until it answers (at most `max_tool_rounds` model calls).
    When the rounds run out it returns the last reply's text, which is often empty: the model still wanted a tool."""
    rt = context.runtime()
    by_name = {t.name: t for t in tools}
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message(state, request, after)}]
    prompt = _prompt(system_prompt, request, after)
    reply = None
    for _ in range(rt.llm.tables.max_tool_rounds):
        reply = await engine.invoke(rt, node_name, system_prompt, messages, tools=list(tools), prompt=prompt, node_id=node_id, parts=parts)
        messages.append(reply.message())
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            if call.error is not None:
                result: Any = f"Tool {call.name!r}: {call.error}"
            else:
                result = await _call_tool(rt, node_name, by_name, call.name, call.args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return reply.text if reply is not None else ""


async def _call_tool(rt: Runtime, node_name: str, by_name: dict[str, ToolSpec], name: str, args: dict[str, Any]) -> Any:
    """One tool call of an agent's turn - through the `before_tool` hook and the approval gate; a failure is reported back
    to the model (or fails the agent's step, for `failing_tools`)."""
    selected = by_name.get(name)
    if selected is None:
        return f"Unknown tool {name!r}"
    metadata = selected.metadata or {}
    server = metadata.get("mbse_server")
    tool_id = metadata.get("mbse_tool")  # the IR's capability id; generated tools are known by name
    if await rt.hooks.call("before_tool", ToolRequest(node_name, name, args, server)) is False:
        return f"Tool {name!r}: the call was blocked by a policy."
    if not await tool_gate(rt, node_name, name, args, server, tool_id=tool_id):
        return f"Tool {name!r}: the call was denied by a person."
    try:
        return await selected.ainvoke(args)
    except Exception as error:  # report tool failures back to the model
        if (tool_id or name) in rt.llm.tables.failing_tools:  # ... or fail the agent's step, so its exception flow can catch it
            if getattr(error, "mbse_type", None) is None:
                with contextlib.suppress(AttributeError):
                    failures.attach(error, mbse_type="tool", mbse_step=node_name)
            raise
        return f"Tool {name!r} failed: {error}"
