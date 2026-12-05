# SPDX-License-Identifier: Apache-2.0
"""«read», «call» and «getPrompt»: a resource, a tool or a prompt without an LLM.

The source is an MCP server (`mcp_read_resource` / `mcp_call_tool` / `mcp_get_prompt` on the server's key) or a
capability function of the package (the code provider's `resource` / `tool` / `prompt`). With no source nothing is
wired and the step writes nothing. The result goes to the step's key when it has one (an append key gets it as one
item); without a key the call still happens and its result is dropped.

Argument rules, as the generated code had them:
- read: a `{name}` of the URI template is replaced by `str(value)` for each bound name; an unbound `{name}` stays as
  written in a server URI, while a capability's parameters are all passed (`str(value)`; an unbound one is
  `str(state.get(name, ""))`);
- call: the arguments are the raw values, no `str`;
- prompt: every argument is `str(value)`.

`capability_tool` is a tool capability as an agent or a «call» step runs it: a tool whose body is a pinned «code» step
runs that body as the step itself would (`usercode.run_tool_code`), so its failure carries the code and the call's
inputs and its code may come from data (the tool-repair loop).
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from typing import Any

from mbse_runtime import context, mcp, usercode
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.toolspec import ToolSpec

URI_PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")  # `{name}` in a URI template


def build_read(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    where = node["title"]
    bindings = {name: compile_value(ref, load.expressions, where=f"{where}: {name}") for name, ref in node["bindings"].items()}
    store = _store(node["key"], load)
    source = node["source"]
    if source is None:
        return _nothing
    if "server" in source:
        server = source["server"]
        parts = _template(node["uri"], bindings)

        async def read_from_server(state: Mapping[str, Any]) -> dict[str, Any]:
            return store(await mcp.mcp_read_resource(server, _fill(parts, bindings, state)))

        return read_from_server
    capability = _capability(load, source["capability"])
    function = load.code.resource(capability)
    values = {name: bindings.get(name) or _state_text(name) for name in _parameters(capability)}

    async def read_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        result = await _result(function(**{name: str(value(state)) for name, value in values.items()}))
        return store(str(result))

    return read_from_function


def build_call(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    arguments = _arguments(node, load)
    store = _store(node["key"], load)
    source = node["source"]
    if source is None:
        return _nothing
    tool = node["tool"]
    if "server" in source:
        server = source["server"]

        async def call_on_server(state: Mapping[str, Any]) -> dict[str, Any]:
            return store(await mcp.mcp_call_tool(server, tool, {name: value(state) for name, value in arguments}))

        return call_on_server
    spec = capability_tool(_capability(load, source["capability"]), load)

    async def call_function(state: Mapping[str, Any]) -> dict[str, Any]:
        return store(str(await spec.ainvoke({name: value(state) for name, value in arguments})))

    return call_function


def build_prompt(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    arguments = _arguments(node, load)
    store = _store(node["key"], load)
    source = node["source"]
    if source is None:
        return _nothing
    prompt = node["prompt"]
    if "server" in source:
        server = source["server"]

        async def prompt_from_server(state: Mapping[str, Any]) -> dict[str, Any]:
            return store(await mcp.mcp_get_prompt(server, prompt, {name: str(value(state)) for name, value in arguments}))

        return prompt_from_server
    function = load.code.prompt(_capability(load, source["capability"]))

    async def prompt_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        result = await _result(function(**{name: str(value(state)) for name, value in arguments}))
        return store(str(result))

    return prompt_from_function


def capability_tool(capability: Mapping[str, Any], load: LoadContext) -> ToolSpec:
    """A tool capability as the code provider gives it; one whose body is a pinned «code» step (`source`) runs through
    `usercode.run_tool_code`, like a «code» step through `run_code`: a failure carries the body's code and the call's
    inputs, and with a `patch` its code comes from data - the run's state, read when the tool is called - once the
    replacement passed the safety gate, in a separate process."""
    spec = load.code.tool(capability)
    source = capability.get("source")
    if source is None:
        return spec
    name = capability["name"]
    own = spec.run
    patch = capability.get("patch")
    if patch is None:

        async def run_body(args: dict[str, Any]) -> Any:
            return await usercode.run_tool_code(name, own, args or {}, source)

    else:
        value = compile_value(patch["value"], load.expressions, where=f"{name}: patch")
        signature = patch["signature"]
        pins = tuple(patch["pins"])
        examples = tuple((e["inputs"], e["expected"]) for e in patch["examples"])

        async def run_body(args: dict[str, Any]) -> Any:
            return await usercode.run_tool_code(
                name,
                own,
                args or {},
                source,
                patch=usercode.bound_text(value(context.run_state())),
                signature=signature,
                pins=pins,
                examples=examples,
            )

    return ToolSpec(spec.name, spec.description, spec.parameters, run_body, dict(spec.metadata or {}))


# --- helpers ---------------------------------------------------------------------------------------------------------


def _nothing(state: Mapping[str, Any]) -> dict[str, Any]:
    """Nothing is wired into the step's bottom port."""
    return {}


def _arguments(node: Mapping[str, Any], load: LoadContext) -> list[tuple[str, Value]]:
    return [(a["name"], compile_value(a["value"], load.expressions, where=f"{node['title']}: {a['name']}")) for a in node["arguments"]]


def _store(key: str | None, load: LoadContext) -> Callable[[Any], dict[str, Any]]:
    if key is None:  # the call happened; its result is not stored
        return lambda value: {}
    if key in load.keys and load.keys[key].reducer == "append":
        return lambda value: {key: [value]}
    return lambda value: {key: value}


def _capability(load: LoadContext, capability_id: str) -> Mapping[str, Any]:
    for capability in load.model["capabilities"]:
        if capability["id"] == capability_id:
            return capability
    raise ValueError(f"the model has no capability {capability_id!r}")


def _parameters(capability: Mapping[str, Any]) -> list[str]:
    return list((capability.get("parameters") or {}).get("properties", {}))


def _state_text(name: str) -> Value:
    return lambda state: state.get(name, "")


async def _result(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _template(uri: str, bindings: Mapping[str, Value]) -> list[str | tuple[str]]:
    """The URI split into literal text and the names of its bound `{name}` segments (an unbound one stays literal)."""
    parts: list[str | tuple[str]] = []
    last = 0
    for match in URI_PLACEHOLDER.finditer(uri):
        if match.group(1) in bindings:
            parts.append(uri[last : match.start()])
            parts.append((match.group(1),))
            last = match.end()
    parts.append(uri[last:])
    return parts


def _fill(parts: list[str | tuple[str]], bindings: Mapping[str, Value], state: Mapping[str, Any]) -> str:
    return "".join(part if isinstance(part, str) else str(bindings[part[0]](state)) for part in parts)
