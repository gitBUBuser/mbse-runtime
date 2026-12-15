# SPDX-License-Identifier: Apache-2.0
"""One tool call: the one implementation an agent's tool loop and a `call_tool` step with a tool handle share.

A call goes through, in order: its arguments (a model's that were not a JSON object are reported), the tool's name
among the tools offered, the `before_tool` hook (False blocks it), the approval gate (llm/gate.py) and the tool itself.
What the model is told is the tool's result, or one of these texts:

    Tool 'x': <why its arguments were not a JSON object>
    Unknown tool 'x'
    Tool 'x': the call was blocked by a policy.
    Tool 'x': the call was denied by a person.
    Tool 'x' failed: <the error>

A tool that raises is reported this way, unless its failure fails the step: a tool of the LLM tables'
`failing_tools` (by capability id, else by name), or any tool when the caller asks (`fail_step`). The failure is then
tagged with the step (category `tool`) and raised, so the step's exception flow can catch it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures
from mbse_runtime.llm import trace
from mbse_runtime.llm.gate import tool_verdict
from mbse_runtime.llm.protocol import ToolCall, ToolRequest
from mbse_runtime.toolspec import ToolSpec

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime


async def run(
    rt: Runtime,
    node_name: str,
    offered: Mapping[str, ToolSpec],
    call: ToolCall,
    outcome: dict[str, Any] | None = None,
    *,
    fail_step: bool = False,
) -> Any:
    """One call of one of the `offered` tools (by name) for the step `node_name` (its title): the tool's result, or the
    text the model is told instead. `outcome` gets the gate's verdict (`approval`) and the failure the model is told
    of (`error`)."""
    outcome = {} if outcome is None else outcome
    if call.error is not None:
        outcome["error"] = call.error
        return f"Tool {call.name!r}: {call.error}"
    return await call_tool(rt, node_name, offered, call.name, call.args, outcome, fail_step=fail_step)


async def call_tool(
    rt: Runtime,
    node_name: str,
    offered: Mapping[str, ToolSpec],
    name: str,
    args: dict[str, Any],
    outcome: dict[str, Any] | None = None,
    *,
    fail_step: bool = False,
) -> Any:
    """`run` for arguments that are an object: through the `before_tool` hook and the approval gate; a failure is
    reported back to the model, or fails the step (`failing_tools`, `fail_step`)."""
    outcome = {} if outcome is None else outcome
    selected = offered.get(name)
    if selected is None:
        outcome["error"] = f"Unknown tool {name!r}"
        return f"Unknown tool {name!r}"
    metadata = selected.metadata or {}
    server = metadata.get("mbse_server")
    tool_id = metadata.get("mbse_tool")  # the IR's capability id; generated tools are known by name
    if await rt.hooks.call("before_tool", ToolRequest(node_name, name, args, server, trace.inner_path())) is False:
        outcome["approval"] = "blocked"
        return f"Tool {name!r}: the call was blocked by a policy."
    outcome["approval"] = await tool_verdict(rt, node_name, name, args, server, tool_id=tool_id)
    if outcome["approval"] == "denied":
        return f"Tool {name!r}: the call was denied by a person."
    try:
        return await selected.ainvoke(args)
    except Exception as error:  # report tool failures back to the model
        if fail_step or (tool_id or name) in rt.llm.tables.failing_tools:  # ... or fail the step, so its exception flow can catch it
            if getattr(error, "mbse_type", None) is None:
                with contextlib.suppress(AttributeError):
                    failures.attach(error, mbse_type="tool", mbse_step=node_name, **_where())
            raise
        outcome["error"] = str(error)
        return f"Tool {name!r} failed: {error}"


def ran(outcome: Mapping[str, Any]) -> bool:
    """Whether the tool ran and returned (an `outcome` that `run` filled)."""
    return "error" not in outcome and outcome.get("approval") not in ("denied", "blocked")


def _where() -> dict[str, str]:
    """`mbse_path` for a failure of a tool a step of a frame called: the step's full path (`failures.error_info`); an
    agent turn's tool call: its inner step's."""
    node = context.current_node()
    if context.current_frame() is not None and node is not None:
        return {"mbse_path": f"{context.place_path()}/{node.name}"}
    inner = trace.INNER_STEP.get()
    return {"mbse_path": f"{inner.path}/{inner.node}"} if inner is not None else {}
