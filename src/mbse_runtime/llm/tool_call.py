# SPDX-License-Identifier: Apache-2.0
"""One tool call: the one implementation an agent's tool loop and a `call_tool` step with a tool handle share.

Every tool call - an agent's, a `call_tool` step's with a tool handle and a direct `call_tool` step's - runs through
`invoke`: its arguments are checked against the tool's schema (unless the tool has none to check), then the `before_tool`
hook (False blocks it), the approval gate (llm/gate.py) and the tool itself, once. A blocked or denied call raises
(`ToolBlocked`, `ToolDenied`) before anything runs. `call_tool` is the form a model's call takes: arguments that were
not a JSON object are reported, the tool's name must be among the tools offered, and what the model is told is the
tool's result, or one of these texts:

    Tool 'x': <why its arguments were not a JSON object>
    Unknown tool 'x'
    Tool 'x': the call was blocked by a policy.
    Tool 'x': the call was denied by a person.
    Tool 'x' failed: <the error>

A tool that raises is reported this way, unless its failure fails the step: a tool of the LLM tables'
`failing_tools` (an MCP tool by its server's list, a capability by id, else by name), or any tool when the caller asks
(`fail_step`). The failure is then tagged with the step and its own category (`tool`, or `timeout` for a call that ran
out of time) and raised, so the step's exception flow can catch it. A tool's own error result (`ToolErrorReply`: an MCP
tool's `isError` reply) is no failure of the call: the model is told its text as the result, unless it fails the step.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures
from mbse_runtime.llm import trace
from mbse_runtime.llm.gate import tool_verdict
from mbse_runtime.llm.protocol import ToolCall, ToolRequest
from mbse_runtime.toolspec import ToolBlocked, ToolDenied, ToolErrorReply, ToolSpec, check_arguments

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
    try:
        return await invoke(rt, node_name, selected, args, outcome)
    except ToolBlocked:
        return f"Tool {name!r}: the call was blocked by a policy."
    except ToolDenied:
        return f"Tool {name!r}: the call was denied by a person."
    except Exception as error:  # report tool failures back to the model
        if getattr(error, "mbse_policy", False):  # a hook or an approval channel that failed: the call must not go through
            raise
        if fail_step or _fails_the_step(rt, name, server, tool_id):  # ... or fail the step, so its exception flow can catch it
            if getattr(error, "mbse_type", None) is None:
                with contextlib.suppress(AttributeError):
                    failures.attach(error, mbse_type=failures.category(error, "tool"), mbse_step=node_name, **_where())
            raise
        if isinstance(error, ToolErrorReply):  # the tool's own error result: the model reads it as the result
            return error.text
        outcome["error"] = str(error)
        return f"Tool {name!r} failed: {error}"


async def invoke(
    rt: Runtime,
    node_name: str,
    spec: ToolSpec,
    args: dict[str, Any],
    outcome: dict[str, Any] | None = None,
    *,
    covered_by: tuple[str, str] | None = None,
) -> Any:
    """The one call of a tool: its arguments checked (`toolspec.check_arguments`; a tool that says its arguments cannot
    be checked is not), the `before_tool` hook once, the gate, then the tool once. `outcome` gets the gate's verdict
    (`approval`). Raises `ToolBlocked` or `ToolDenied` when the hook or a person stopped the call (nothing ran), the
    tool's own failure otherwise. `covered_by`: the «approval» step the calling step names, by its id, and the answer it
    accepts (llm/gate.py)."""
    outcome = {} if outcome is None else outcome
    metadata = spec.metadata or {}
    server = metadata.get("mbse_server")
    tool_id = metadata.get("mbse_tool")
    if metadata.get("mbse_args") != "unchecked":
        check_arguments(args, spec.parameters)
    try:
        stopped = await rt.hooks.call("before_tool", ToolRequest(node_name, spec.name, args, server, trace.inner_path())) is False
        if not stopped:
            outcome["approval"] = await tool_verdict(rt, node_name, spec.name, args, server, tool_id=tool_id, covered_by=covered_by)
    except Exception as error:  # a policy that fails must not let the call through, nor be told to the model as a tool failure
        with contextlib.suppress(AttributeError):
            failures.attach(error, mbse_policy=True)
        raise
    if stopped:
        outcome["approval"] = "blocked"
        raise ToolBlocked(spec.name)
    if outcome["approval"] == "denied":
        raise ToolDenied(spec.name)
    return await spec.ainvoke(args)


def _fails_the_step(rt: Runtime, name: str, server: str | None, tool_id: str | None) -> bool:
    """Whether the tool's failure fails the step by its own rule: an MCP tool by its server's `failing_tools` (the same
    name on another server is another rule), a capability by its id, else a tool of older generated code by its name."""
    tables = rt.llm.tables
    if tool_id is None and server is not None:
        return name in tables.server_failing_tools.get(server, ())
    return (tool_id or name) in tables.failing_tools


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
