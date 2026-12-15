# SPDX-License-Identifier: Apache-2.0
"""Tool handles: a tool as data that a `list_tools` step makes and an `llm_call` or `call_tool` step takes.

    {"handle": "Main#1/tools#1[0]", "name": "search", "description": "Search the docs.",
     "parameters": {"type": "object", ...}, "source": {"capability": "cap_search"}}

`source` is `{"capability": id}`, `{"activity": id}` or `{"server": key}`. `handle` is "<run path>/<list_tools step
name>#<n>[<i>]": n counts that step's runs at that run path from 1, i is the tool's place in its list.

A handle is plain JSON: it goes through the state, copies and events like any value. What makes it usable is the run's
registry, where `mint` keeps each handle as it was made with the tool itself (its function, its approval keys). It
belongs to the top-level run (`RunResources`), so calls and map items inside it share it. `resolve` gives the tool of
a handle only when the registry knows it and the value is exactly as it was made: data, a model's answer or a
constant cannot name a tool that no `list_tools` step offered, nor change what a model is told about it. A handle
from another run (or from before a restart: nothing is kept) is stale. This guards the run's data, not the process:
Python code of the package can reach anything anyway.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from mbse_runtime import context
from mbse_runtime.errors import ToolHandleError
from mbse_runtime.toolspec import ToolSpec

_KEY = "tool_handles"


def _registry(where: str) -> dict[str, Any]:
    resources = context.resources()
    if resources is None:
        raise ToolHandleError(f"{where}: tool handles exist only inside a run")
    return resources.values.setdefault(_KEY, {"minted": {}, "lists": {}})


def mint(tools: Sequence[tuple[ToolSpec, Mapping[str, str]]], node_name: str) -> list[dict[str, Any]]:
    """Handles for these tools (each with where it is from), made by the running `list_tools` step `node_name`."""
    run = context.current_run()
    registry = _registry(node_name)
    path = run.path if run is not None else ""
    lists: dict[tuple[str, str], int] = registry["lists"]
    number = lists[(path, node_name)] = lists.get((path, node_name), 0) + 1
    handles: list[dict[str, Any]] = []
    for index, (spec, source) in enumerate(tools):
        handle = {
            "handle": f"{path}/{node_name}#{number}[{index}]",
            "name": spec.name,
            "description": spec.description,
            "parameters": copy.deepcopy(spec.parameters),
            "source": dict(source),
        }
        registry["minted"][handle["handle"]] = (copy.deepcopy(handle), spec)
        handles.append(handle)
    return handles


def resolve(value: Any, where: str) -> ToolSpec:
    """The tool of a handle; `ToolHandleError` (naming the step `where` and the tool) for anything else."""
    return _resolve(value, where)[1]


def _resolve(value: Any, where: str) -> tuple[dict[str, Any], ToolSpec]:
    name = value.get("name") if isinstance(value, Mapping) else None
    shown = repr(name) if isinstance(name, str) else "a tool"
    token = value.get("handle") if isinstance(value, Mapping) else None
    entry = _registry(where)["minted"].get(token) if isinstance(token, str) else None
    if entry is None:
        raise ToolHandleError(f"{where}: the tool handle of {shown} was not made by a list_tools step of this run (forged or stale)")
    if value != entry[0]:
        raise ToolHandleError(f"{where}: the tool handle of {shown} was changed after list_tools made it")
    return entry


def offered(values: Any, where: str) -> dict[str, ToolSpec]:
    """The tools of a list of handles, by name. One tool listed twice is offered once; two tools of one name from
    different places fail (a model could not tell them apart)."""
    if not isinstance(values, list):
        raise ToolHandleError(f"{where}: tools is a list of tool handles (got {type(values).__name__})")
    tools: dict[str, ToolSpec] = {}
    sources: dict[str, Any] = {}
    for value in values:
        minted, spec = _resolve(value, where)
        if spec.name in sources and sources[spec.name] != minted["source"]:
            raise ToolHandleError(f"{where}: two of the tools offered are named {spec.name!r}")
        tools[spec.name], sources[spec.name] = spec, minted["source"]
    return tools
