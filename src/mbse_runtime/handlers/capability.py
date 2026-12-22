# SPDX-License-Identifier: Apache-2.0
"""«read», «call» and «getPrompt»: a resource, a tool or a prompt without an LLM.

The source is an MCP server (`mcp_read_resource` / `mcp_call_tool` / `mcp_get_prompt` on the server's key) or a
capability function of the package (the code provider's `resource` / `tool` / `prompt`). With no source nothing is
wired and the step writes nothing. The result goes to the step's key when it has one (an append key gets it as one
item); without a key the call still happens and its result is dropped.

Argument rules, as the generated code had them:
- read: the URI template is filled by the one rule of `text` (a `{name}` nothing fills fails the step before any
  request); a capability's parameters are all passed as text (`text.value_text`; an unbound one that is not a
  placeholder takes the state key of its name);
- call: the arguments are the raw values;
- prompt: every argument is `text.value_text(value)`.

A «call» step with a tool handle (`call` or `handle` set) is the other form of `call_tool`: `handlers.tool_call`.

`capability_tool` is a tool capability as an agent or a «call» step runs it: a tool whose body is a pinned «code» step
runs that body as the step itself would (`usercode.run_tool_code`), so its failure carries the code and the call's
inputs and its code may come from data (the tool-repair loop).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping
from typing import Any

from mbse_runtime import context, mcp, offline, stepio, usercode
from mbse_runtime import keys as keys_mod
from mbse_runtime.handlers import LoadContext, StepFunction, reads_only
from mbse_runtime.ir.text import bound_text, placeholders_of, resolve, snake, uri_filler, value_text
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.toolspec import ToolSpec


def build_read(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return _with_script(node, _build_read(node, load))


def _build_read(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    where = node["title"]
    bindings = {name: compile_value(ref, load.expressions, where=f"{where}: {name}") for name, ref in node["bindings"].items()}
    key = node["key"]
    keys = load.keys
    source = node["source"]
    if source is None:
        return _nothing
    keys_read = {name: ref["key"] for name, ref in node["bindings"].items() if ref.get("kind") == "key"}
    if "server" in source:
        server = source["server"]
        fill = uri_filler(node["uri"], bindings, keys=keys_read)

        @reads_only
        async def read_from_server(state: Mapping[str, Any]) -> dict[str, Any]:
            uri = fill(state)
            stepio.inputs(server=server, uri=uri)
            return keys_mod.write_entry(keys, key, await _read(server, uri))

        return read_from_server
    capability = _capability(load, source["capability"])
    function = load.code.resource(capability)
    parameters = resource_parameters(capability, node["uri"])
    in_uri = set(resolve(placeholders_of(node["uri"]), parameters).values())
    values = {name: bindings.get(name) or _state_value(name, None if name in in_uri else "") for name in parameters}
    check = uri_filler(node["uri"], values, keys=keys_read)

    @reads_only
    async def read_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        check(state)  # every placeholder has a value, else the function is not called
        kwargs = {name: value_text(value(state)) for name, value in values.items()}
        stepio.inputs(capability=source["capability"], parameters=kwargs)
        result = await context.call_fn(function, **kwargs)
        stepio.outputs(text=str(result), size=len(str(result)))
        return keys_mod.write_entry(keys, key, str(result))

    return read_from_function


def build_call(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    from mbse_runtime.handlers import tool_call

    build = tool_call.build if tool_call.uses_handles(node) else _build_call
    return _with_script(node, build(node, load))


def _build_call(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    arguments = _arguments(node, load)
    key = node["key"]
    keys = load.keys
    source = node["source"]
    if source is None:
        return _nothing
    tool = node["tool"]
    title = node["title"]
    covered = _covering(node, load)
    if "server" in source:
        server = source["server"]

        async def call_on_server(state: Mapping[str, Any]) -> dict[str, Any]:
            given = {name: value(state) for name, value in arguments}
            stepio.inputs(server=server, tool=tool, arguments=given)
            spec = await mcp.direct_spec(server, tool)
            result = await _gated(title, spec, given, covered)
            stepio.outputs(result=result)
            return keys_mod.write_entry(keys, key, result)

        return call_on_server
    capability = _capability(load, source["capability"])
    spec = capability_tool(capability, load)
    spec.metadata = {**(spec.metadata or {}), "mbse_tool": capability["id"]}  # its approval rule's key

    async def call_function(state: Mapping[str, Any]) -> dict[str, Any]:
        given = {name: value(state) for name, value in arguments}
        stepio.inputs(capability=source["capability"], tool=tool, arguments=given)
        result = str(await _gated(title, spec, given, covered))
        stepio.outputs(result=result)
        return keys_mod.write_entry(keys, key, result)

    return call_function


def build_prompt(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return _with_script(node, _build_prompt(node, load))


def _build_prompt(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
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
            given = {name: value_text(value(state)) for name, value in arguments}
            stepio.inputs(server=server, prompt=prompt, arguments=given)
            text = await mcp.mcp_get_prompt(server, prompt, given)
            stepio.outputs(text=text)
            return keys_mod.write_entry(keys, key, text)

        return prompt_from_server
    function = load.code.prompt(_capability(load, source["capability"]))

    @reads_only
    async def prompt_from_function(state: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = {name: value_text(value(state)) for name, value in arguments}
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


def _covering(node: Mapping[str, Any], load: LoadContext) -> tuple[tuple[str, str], str | None] | None:
    """The approval step a call names (`covered_by`): its id with the answer the call accepts, and its title."""
    named = node.get("covered_by")
    if not named:
        return None
    approval = named["approval"]
    title = next((n["title"] for a in load.model.get("activities", ()) for n in a.get("nodes", ()) if n["id"] == approval), None)
    return (approval, str(named["accepted"])), title


async def _gated(title: str, spec: ToolSpec, args: dict[str, Any], covered: tuple[tuple[str, str], str | None] | None) -> Any:
    """One direct call through the one gate (`llm.tool_call.invoke`), asked as the acting step; the verdict is reported."""
    from mbse_runtime import pipeline
    from mbse_runtime.llm import tool_call

    acting = context.acting_step()
    outcome: dict[str, Any] = {}
    if (spec.metadata or {}).get("mbse_args") == "unchecked":
        stepio.note(arguments_checked=False)  # a name only: there was no schema to check them against
    try:
        return await tool_call.invoke(
            context.runtime(),
            acting.title if acting is not None else title,
            spec,
            args,
            outcome,
            covered_by=covered[0] if covered else None,
        )
    finally:
        verdict = outcome.get("approval")
        if verdict not in (None, "free"):  # a rule applied: the step says how the call got through (or not)
            stepio.outputs(approval=verdict)
            pipeline.report(tool=spec.name, approval=verdict, covered_by=covered[1] if covered and verdict == "covered" else None)


async def _read(server: str, uri: str) -> str:
    """A resource of an MCP server, reported with its size (`stepio`)."""
    text = await mcp.mcp_read_resource(server, uri)
    stepio.outputs(text=text, size=len(text))
    return text


def _with_script(node: Mapping[str, Any], step: StepFunction) -> StepFunction:
    """The step function run under `offline.step_script`, so its own dry-run lines answer it (its marks are kept)."""
    if step is _nothing or "id" not in node:  # (a node built by hand: it has no lines to look for)
        return step

    @functools.wraps(step)
    async def scripted(state: Mapping[str, Any]) -> Any:
        with offline.step_script(node["id"]):
            result = step(state)
            return await result if inspect.isawaitable(result) else result

    return scripted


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


def resource_parameters(capability: Mapping[str, Any], uri: str) -> list[str]:
    """A resource function's parameters: the model's, else one per placeholder of its URI (snake_case)."""
    listed = list((capability.get("parameters") or {}).get("properties") or {})
    return listed or list(dict.fromkeys(snake(p) for p in placeholders_of(uri)))


def _state_value(name: str, absent: str | None) -> Value:
    return lambda state: state.get(name, absent)
