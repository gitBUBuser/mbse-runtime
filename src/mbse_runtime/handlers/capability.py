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

A «call» step with a tool handle (`call` or `handle` set) is the other form of `call_tool`: `handlers.tool_call`.

`capability_tool` is a tool capability as an agent or a «call» step runs it: a tool whose body is a pinned «code» step
runs that body as the step itself would (`usercode.run_tool_code`), so its failure carries the code and the call's
inputs and its code may come from data (the tool-repair loop).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mbse_runtime import context, mcp, stepio, usercode
from mbse_runtime import keys as keys_mod
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.ir.text import bound_text, uri_filler
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.toolspec import ToolSpec


def build_read(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    where = node["title"]
    bindings = {name: compile_value(ref, load.expressions, where=f"{where}: {name}") for name, ref in node["bindings"].items()}
    key = node["key"]
    keys = load.keys
    source = node["source"]
    if source is None:
        return _nothing
    if "server" in source:
        server = source["server"]
        fill = uri_filler(node["uri"], bindings)

        @reads_only
        async def read_from_server(state: Mapping[str, Any]) -> dict[str, Any]:
            uri = fill(state)
            stepio.inputs(server=server, uri=uri)
            return keys_mod.write_entry(keys, key, await _read(server, uri))

        return read_from_server
    capability = _capability(load, source["capability"])
    function = load.code.resource(capability)
    values = {name: bindings.get(name) or _state_text(name) for name in _parameters(capability)}

    @reads_only
    async def read_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = {name: str(value(state)) for name, value in values.items()}
        stepio.inputs(capability=source["capability"], parameters=kwargs)
        result = await context.call_fn(function, **kwargs)
        stepio.outputs(text=str(result), size=len(str(result)))
        return keys_mod.write_entry(keys, key, str(result))

    return read_from_function


def build_call(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    from mbse_runtime.handlers import tool_call

    if tool_call.uses_handles(node):
        return tool_call.build(node, load)
    arguments = _arguments(node, load)
    key = node["key"]
    keys = load.keys
    source = node["source"]
    if source is None:
        return _nothing
    tool = node["tool"]
    if "server" in source:
        server = source["server"]

        async def call_on_server(state: Mapping[str, Any]) -> dict[str, Any]:
            given = {name: value(state) for name, value in arguments}
            stepio.inputs(server=server, tool=tool, arguments=given)
            result = await mcp.mcp_call_tool(server, tool, given)
            stepio.outputs(result=result)
            return keys_mod.write_entry(keys, key, result)

        return call_on_server
    spec = capability_tool(_capability(load, source["capability"]), load)

    async def call_function(state: Mapping[str, Any]) -> dict[str, Any]:
        given = {name: value(state) for name, value in arguments}
        stepio.inputs(capability=source["capability"], tool=tool, arguments=given)
        result = str(await spec.ainvoke(given))
        stepio.outputs(result=result)
        return keys_mod.write_entry(keys, key, result)

    return call_function


def build_prompt(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    arguments = _arguments(node, load)
    key = node["key"]
    keys = load.keys
    source = node["source"]
    if source is None:
        return _nothing
    prompt = node["prompt"]
    if "server" in source:
        server = source["server"]

        @reads_only
        async def prompt_from_server(state: Mapping[str, Any]) -> dict[str, Any]:
            given = {name: str(value(state)) for name, value in arguments}
            stepio.inputs(server=server, prompt=prompt, arguments=given)
            text = await mcp.mcp_get_prompt(server, prompt, given)
            stepio.outputs(text=text)
            return keys_mod.write_entry(keys, key, text)

        return prompt_from_server
    function = load.code.prompt(_capability(load, source["capability"]))

    @reads_only
    async def prompt_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = {name: str(value(state)) for name, value in arguments}
        stepio.inputs(capability=source["capability"], prompt=prompt, arguments=kwargs)
        result = await context.call_fn(function, **kwargs)
        stepio.outputs(text=str(result))
        return keys_mod.write_entry(keys, key, str(result))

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
                patch=bound_text(value(context.run_state())),
                signature=signature,
                pins=pins,
                examples=examples,
                node_id=capability["id"],
            )

    return ToolSpec(spec.name, spec.description, spec.parameters, run_body, dict(spec.metadata or {}))


# --- helpers ---------------------------------------------------------------------------------------------------------


async def _read(server: str, uri: str) -> str:
    """A resource of an MCP server, reported with its size (`stepio`)."""
    text = await mcp.mcp_read_resource(server, uri)
    stepio.outputs(text=text, size=len(text))
    return text


def _nothing(state: Mapping[str, Any]) -> dict[str, Any]:
    """Nothing is wired into the step's bottom port."""
    return {}


def _arguments(node: Mapping[str, Any], load: LoadContext) -> list[tuple[str, Value]]:
    return [(a["name"], compile_value(a["value"], load.expressions, where=f"{node['title']}: {a['name']}")) for a in node["arguments"]]


def _capability(load: LoadContext, capability_id: str) -> Mapping[str, Any]:
    for capability in load.model["capabilities"]:
        if capability["id"] == capability_id:
            return capability
    raise ValueError(f"the model has no capability {capability_id!r}")


def _parameters(capability: Mapping[str, Any]) -> list[str]:
    return list((capability.get("parameters") or {}).get("properties", {}))


def _state_text(name: str) -> Value:
    return lambda state: state.get(name, "")
