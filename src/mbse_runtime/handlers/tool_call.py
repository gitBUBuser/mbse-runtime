# SPDX-License-Identifier: Apache-2.0
"""`call_tool` with a tool handle: one call of a tool a `list_tools` step offered, as an agent's tool loop makes it.

Two forms (the «call» fields of the other form stay empty: `"source": null, "tool": "", "key": null`):

    {"kind": "call_tool", ..., "call": {"kind": "key", "key": "calls", "path": [0]}, "tools": {"kind": "key", "key": "tools"},
     "arguments": [], "results": [{"key": "messages", "param": "message"}]}
    {"kind": "call_tool", ..., "handle": {"kind": "key", "key": "tools", "path": [0]},
     "arguments": [{"name": "q", "value": {...}}], "results": [{"key": "found", "param": "result"}]}

`call` is a tool call a model asked for (an `llm_call` step's `tool_calls` item) among the handles `tools` offered it;
`handle` is one tool, called with the `arguments`. A handle that no `list_tools` step of the run made, or that was
changed, fails the step.

The call goes through `llm.tool_call.run`, as in an agent's tool loop: the `before_tool` hook, the approval gate (the
question names the acting step; "allow always" is remembered in its update) and the tool. A tool that raises is
reported to the model (`on_failure` "report_to_model", the default) or fails the step ("fail_step"; a tool of
`failing_tools` - an MCP tool by its server's list - fails it either way). A tool's own error result (an MCP `isError` reply)
is told to the model as the result unless it fails the step, and a failure keeps its own category (`timeout` stays `timeout`). An unknown tool, arguments that were not an object, a call the hook blocked or a
person denied are always reported: the tool did not run.

Outputs (`results`): `result` (what the tool returned; null when it did not run or failed), `message` (the tool
message that tells the model: the result as text, or why there is none; without a `call` it has no tool_call_id),
`error` (the failure the model is told of, or null) and `approval` (the gate's verdict - free, allowlist,
remembered, once, always, denied - or blocked; null when the call never reached the gate). Its `node_started` names the
tool and its arguments (`tool`, `args`, `server`, `tool_id`: `announce`); its `node_finished` names the tool and carries
the text and the verdict, and inside an activity that acts as one step the failure the model is told of (`error`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from mbse_runtime import context, pipeline, stepio
from mbse_runtime.handlers import LoadContext, StepFunction, announces, reads_only
from mbse_runtime.handlers.outputs import ir_error, results, write
from mbse_runtime.ir.values import compile_value
from mbse_runtime.llm import handles, tool_call
from mbse_runtime.llm.messages import tool_call_from, tool_message
from mbse_runtime.llm.protocol import ToolCall

OUTPUTS = ("result", "message", "error", "approval")
POLICIES = ("report_to_model", "fail_step")
FIELDS = ("call", "tools", "handle", "on_failure", "results")


def uses_handles(node: Mapping[str, Any]) -> bool:
    """Whether a `call_tool` step is this form (any of its fields is set)."""
    return any(node.get(name) is not None for name in FIELDS)


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    title = node["title"]
    _check(node)

    def compiled(name: str) -> Any:
        ref = node.get(name)
        return compile_value(ref, load.expressions, where=f"{title}: {name}") if ref is not None else None

    call, tools, handle, on_failure = compiled("call"), compiled("tools"), compiled("handle"), compiled("on_failure")
    arguments = [(a["name"], compile_value(a["value"], load.expressions, where=f"{title}: {a['name']}")) for a in node["arguments"]]
    bound = results(node, load.keys, OUTPUTS)
    keys = load.keys

    def announce(state: Mapping[str, Any]) -> dict[str, Any]:
        """What the step's `node_started` names: the tool called, its arguments, and its MCP server or capability id."""
        if call is not None:
            asked = tool_call_from(call(state), f"{title}: call")
            spec = handles.offered(tools(state), f"{title}: tools").get(asked.name)
            name, args = asked.name, asked.args
        else:
            spec = handles.resolve(handle(state), f"{title}: handle")
            name, args = spec.name, {argument: value(state) for argument, value in arguments}
        metadata = (spec.metadata or {}) if spec is not None else {}
        return {"tool": name, "args": copy.deepcopy(args), "server": metadata.get("mbse_server"), "tool_id": metadata.get("mbse_tool")}

    @announces(announce)
    @reads_only
    async def call_tool(state: Mapping[str, Any]) -> dict[str, Any]:
        acting = context.acting_step()
        actor = acting.title if acting is not None else title
        policy = on_failure(state) if on_failure is not None else None
        if policy is not None and policy not in POLICIES:
            raise ValueError(f"{title}: on_failure must be report_to_model or fail_step (got {policy!r})")
        if call is not None:
            offered = handles.offered(tools(state), f"{title}: tools")
            asked = tool_call_from(call(state), f"{title}: call")
            asked = ToolCall(asked.id, asked.name, copy.deepcopy(asked.args), asked.error)  # the tool gets its own arguments
            call_id: str | None = asked.id
        else:
            spec = handles.resolve(handle(state), f"{title}: handle")
            offered = {spec.name: spec}
            asked, call_id = ToolCall("", spec.name, copy.deepcopy({name: value(state) for name, value in arguments})), None
        outcome: dict[str, Any] = {}
        known = offered.get(asked.name)
        metadata = (known.metadata or {}) if known is not None else {}
        stepio.inputs(tool=asked.name, arguments=asked.args)
        for field, value in (("server", metadata.get("mbse_server")), ("tool_id", metadata.get("mbse_tool")), ("call_id", call_id)):
            if value is not None:
                stepio.inputs({field: value})  # where the tool is from (an MCP server's instance key, a capability id), the call it answers
        try:
            result = await tool_call.run(context.runtime(), actor, offered, asked, outcome, fail_step=policy == "fail_step")
        finally:
            # the gate's verdict and the failure the model is told of, also when the step fails
            stepio.outputs({name: value for name, value in outcome.items() if name in ("approval", "error")})
        ran = tool_call.ran(outcome)
        values = {
            "result": result if ran else None,
            "message": tool_message(call_id, str(result)),
            "error": outcome.get("error"),
            "approval": outcome.get("approval"),
        }
        stepio.outputs(result=result if ran else None, message=values["message"])
        pipeline.report(tool=asked.name, result=str(result), approval=outcome.get("approval"), error=outcome.get("error"))
        pipeline.set_output(values["result"])
        return write(title, keys, bound, values)

    return call_tool


def _check(node: Mapping[str, Any]) -> None:
    """The form's fields: exactly one of `call` and `handle`, `tools` with `call` only, no arguments with `call`, and
    the other form's fields empty."""
    title = node["title"]
    if (node.get("call") is None) == (node.get("handle") is None):
        raise ir_error(f"{title}: a call_tool step with a tool handle sets exactly one of call and handle")
    if (node.get("call") is None) != (node.get("tools") is None):
        raise ir_error(f"{title}: tools come with call (the handles the model was offered), and only with it")
    if node.get("call") is not None and node["arguments"]:
        raise ir_error(f"{title}: a call brings its own arguments (arguments is empty)")
    if node["source"] is not None or node["tool"] != "" or node["key"] is not None:
        raise ir_error(f'{title}: a call_tool step with a tool handle has no source, tool or key (they are null, "" and null)')
