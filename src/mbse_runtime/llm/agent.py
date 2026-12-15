# SPDX-License-Identifier: Apache-2.0
"""The agent helpers generated code calls: one agent turn, with tools, or filling a schema. All async, all through the
running step's runtime (`context.runtime()`) and its client. The messages are built like this: the agent's
instructions as `system`, one user message of the request, the data store as JSON and the text after it."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, loops
from mbse_runtime.llm import engine, tool_call
from mbse_runtime.llm.protocol import DRAFT_MARKER, Reply, ToolCall
from mbse_runtime.llm.trace import Trace
from mbse_runtime.llm.trace import step as traced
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
    return (await call_llm_reply(node_name, system_prompt, state, request, after, node_id=node_id, parts=parts)).text


async def call_llm_reply(
    node_name: str,
    system_prompt: str,
    state: Any,
    request: str = "",
    after: str = "",
    *,
    node_id: str | None = None,
    parts: Sequence[Mapping[str, str]] | None = None,
) -> Reply:
    """`call_llm`, returning the whole reply (its text, and why it ended: `Reply.ended`)."""
    messages = [{"role": "user", "content": user_message(state, request, after)}]
    return await engine.invoke(
        context.runtime(), node_name, system_prompt, messages, prompt=_prompt(system_prompt, request, after), node_id=node_id, parts=parts
    )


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
        parts=with_draft(parts, draft),
    )


def with_draft(parts: Sequence[Mapping[str, str]] | None, draft: str) -> Sequence[Mapping[str, str]] | None:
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
    trace: Trace | None = None,
) -> str:
    """Runs one agent turn with tools, executing tool calls until it answers (at most the agent's own model calls, else `max_tool_rounds`).
    When the rounds run out it returns the last reply's text, which is often empty: the model still wanted a tool. The
    tools that last reply asked for are not run, as no model would see their results: no `before_tool` hook, no
    approval question, no call. `trace` (the agent handler's turns): each round's model call and each tool call is
    reported as an inner step, and rounds that run out as a warning (llm/trace.py)."""
    rt = context.runtime()
    by_name = {t.name: t for t in tools}
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message(state, request, after)}]
    prompt = _prompt(system_prompt, request, after)
    reply = None
    rounds = loops.Rounds(rt.llm.rounds_for(node_id or node_name))
    if trace is not None:
        trace.rounds = rounds.most
    for round_no in rounds:
        async with traced(trace, "llm_tools", round_no=round_no) as finished:
            reply = await engine.invoke(
                rt, node_name, system_prompt, messages, tools=list(tools), prompt=prompt, node_id=node_id, parts=parts
            )
            finished.update(text=reply.text, tool_calls=[call.name for call in reply.tool_calls], stop_reason=reply.ended())
        messages.append(reply.message())
        if not reply.tool_calls or rounds.last(round_no):  # after the last round, no model would see the tools' results
            break
        for item, call in enumerate(reply.tool_calls):
            result = await _tool_call(rt, node_name, by_name, call, trace, round_no, item)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    if trace is not None and reply is not None and reply.tool_calls:  # a reply without calls ends the loop: the rounds ran out
        trace.rounds_ran_out([call.name for call in reply.tool_calls], reply.text)
    return reply.text if reply is not None else ""


async def _tool_call(
    rt: Runtime, node_name: str, by_name: dict[str, ToolSpec], call: ToolCall, trace: Trace | None, round_no: int, item: int
) -> Any:
    """One tool call the model asked for (`llm.tool_call.run`), reported as an inner step: its name and arguments, then
    what the model gets back, the gate's verdict and a failure the turn goes on from."""
    metadata = (by_name[call.name].metadata or {}) if call.name in by_name else {}
    started = {"args": call.args, "server": metadata.get("mbse_server"), "tool_id": metadata.get("mbse_tool")}
    async with traced(trace, "call_tool", round_no=round_no, item=item, tool=call.name, **started) as finished:
        result = await tool_call.run(rt, node_name, by_name, call, finished)
        finished["result"] = str(result)
    return result
