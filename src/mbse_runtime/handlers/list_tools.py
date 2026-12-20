# SPDX-License-Identifier: Apache-2.0
"""`list_tools`: the tools a model may be offered, as tool handles (llm/handles.py).

    {"kind": "list_tools", "tools": [{"kind": "capability", "id": "cap_search"}, {"kind": "activity", ...}],
     "mcp_servers": ["docs"], "results": [{"key": "tools", "param": "tools"}], ...}

The tools are listed as an «agent» step lists its own (`handlers.toolset`): the capability and activity tools in their
order, then each MCP server's tools (stubs unless MBSE_MCP=live). The one output, `tools`, is the list of their
handles; the step's `node_finished` names them (`tools`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import pipeline, stepio
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.handlers.outputs import results, write
from mbse_runtime.handlers.toolset import tool_lister
from mbse_runtime.llm import handles

OUTPUTS = ("tools",)


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    lister = tool_lister(node["tools"], node["mcp_servers"], load, where=node["title"])
    bound = results(node, load.keys, OUTPUTS)
    name, keys = node["name"], load.keys

    @reads_only
    async def list_tools(state: Mapping[str, Any]) -> dict[str, Any]:
        stepio.inputs(tools=node["tools"], mcp_servers=node["mcp_servers"])  # where the step lists from (instance keys only)
        made = handles.mint(await lister() if lister is not None else [], name)
        stepio.outputs(tools=[{"name": handle["name"], "source": handle["source"]} for handle in made])  # names and origin, no schemas
        pipeline.report(tools=[handle["name"] for handle in made])
        pipeline.set_output(made)
        return write(node["title"], keys, bound, {"tools": made})

    return list_tools
