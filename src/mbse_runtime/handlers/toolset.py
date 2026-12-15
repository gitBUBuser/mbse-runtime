# SPDX-License-Identifier: Apache-2.0
"""The tools a step offers a model: its capability and activity tools (`ToolRef`s, built once when the model loads),
then the tools of its MCP servers (listed when the step runs: `mcp.load_mcp_tools`, stubs unless MBSE_MCP=live).

An «agent» step's turn and a `list_tools` step list them the same way, in that order. Each tool comes with where it is
from - `{"capability": id}`, `{"activity": id}` or `{"server": key}` - which a tool handle shows (llm/handles.py).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from mbse_runtime import compose, context, mcp
from mbse_runtime.handlers import LoadContext
from mbse_runtime.handlers.capability import capability_tool
from mbse_runtime.toolspec import ToolSpec, check_arguments

Listed = list[tuple[ToolSpec, dict[str, str]]]
Lister = Callable[[], Awaitable[Listed]]


def activity_tool(entry: Mapping[str, Any], load: LoadContext) -> ToolSpec:
    """An activity a model calls as a tool: the call runs on the acting step's run state (`as_tool`), as a run below the
    step that calls it (a `call_tool` step, or an agent turn's inner `call_tool`), or as a frame when the activity acts
    as one step; one output comes back as its text, any other number as a JSON object."""
    parameters = dict(entry["parameters"])
    defaults = {name: prop["default"] for name, prop in (parameters.get("properties") or {}).items() if "default" in prop}
    inputs, outputs = list(entry["inputs"]), list(entry["outputs"])
    activity_id = entry["activity"]
    max_depth, recursive = int(entry.get("max_depth") or 0), bool(entry.get("recursive", False))
    callee = next((a for a in load.model.get("activities", ()) if a["id"] == activity_id), {})
    frame_callee = bool(callee.get("acts_as_one_step", False))

    async def run(args: dict[str, Any]) -> str:
        args = check_arguments(args, parameters)
        values = {name: args[name] if name in args else copy.deepcopy(defaults.get(name)) for name in inputs}
        given: dict[str, Any] = {}
        if frame_callee:  # what the model gave is data; an argument it left out is the callee's own default
            given["origins"] = {name: "data" if name in args else "own" for name in inputs}
        _, final = await compose.call(
            lambda: load.activities[activity_id],
            context.run_state(),
            args=values,
            max_depth=max_depth,
            recursive=recursive,
            as_tool=True,
            **given,
        )
        if len(outputs) == 1:
            return str(final.get(outputs[0]))
        return json.dumps({name: final.get(name) for name in outputs}, ensure_ascii=False, default=str)

    return ToolSpec(entry["name"], entry["description"], parameters, run)


def tool_lister(refs: Sequence[Mapping[str, Any]], servers: Sequence[str], load: LoadContext, *, where: str) -> Lister | None:
    """The tools of these `ToolRef`s and MCP servers, in order, each with where it is from (None: there are none).
    `where` names the step in a load failure: a capability the model does not have."""
    if not refs and not servers:
        return None
    capabilities = {c["id"]: c for c in load.model.get("capabilities") or ()}
    fixed: Listed = []
    for ref in refs:
        if ref["kind"] == "activity":
            fixed.append((activity_tool(ref, load), {"activity": ref["activity"]}))
            continue
        capability = capabilities.get(ref["id"])
        if capability is None:
            from mbse_runtime.ir.load import IrError

            raise IrError(f"{where}: a tool names capability {ref['id']!r}, which the model does not have")
        spec = capability_tool(capability, load)
        spec.metadata = {**(spec.metadata or {}), "mbse_tool": capability["id"]}  # its approval rule's key
        fixed.append((spec, {"capability": capability["id"]}))
    server_keys = list(servers)

    async def tools() -> Listed:
        if not server_keys:
            return list(fixed)
        served = [(spec, {"server": str((spec.metadata or {}).get("mbse_server", ""))}) for spec in await mcp.load_mcp_tools(server_keys)]
        return [*fixed, *served]

    return tools
