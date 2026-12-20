# SPDX-License-Identifier: Apache-2.0
"""«agent»: one LLM turn, compiled once from an `AgentConfig`.

In order:
1. the instructions (`prompts/<activity>/<step>.md`): `{{key}}` tokens of the activity's keys and `{{Block.prop}}`
   tokens (the block's value as Python `str()`) filled in one pass (`ir.text.expand`: a filled value is never expanded
   again); instructions from data (`instructions_from`) replace them when they give a non-blank text, and then only
   its `{{key}}` tokens are filled, in one pass;
2. a model from data (`model_from`): `bind_model(<node id>, text.strip())` ("" = its own);
3. the context (every agent has an explicit list): system = the non-data entries with role system,
   user = role user plus data, split at the first data entry into the text before and after the data. Several MCP
   fetches are gathered first (system, before, after), one is awaited where it is rendered; the user's own resource /
   prompt functions run one after the other in a worker thread. Parts that say nothing are left out; parts join with a
   blank line; a resource part is `# Resource <uri template>\\n<text>`. Data: none -> no data section; an entry
   without keys -> the whole state; else those keys (the activity's key order), a missing one as null;
4. the tools: capability tools (the code provider's `tool`), activities as tools, then the MCP servers' tools
   (`handlers.toolset`, as a `list_tools` step lists them);
5. the model call: plain, structured, with tools, or with tools then structured (the draft); the tool listing, every
   model call and every tool call is reported as an inner step of the turn (`llm/trace.py`: frame-tagged node events);
6. the writes: the answer to the plain key, or each pin's field to its key (an append key gets one item); the
   answer for the requirement checks goes to `pipeline.set_output` (structured without tools: the first field).

Interfaces for the team handler: `turn(config, load, title=, node_id=)` (an agent worker's turn) and
`instructions(config, load, title=)` (a lead's instructions and persona as one text, the instructions first).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mbse_runtime import context, mcp, pipeline, stepio
from mbse_runtime import keys as keys_mod
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.handlers.toolset import tool_lister
from mbse_runtime.ir.text import URI_PARAMETER, bound_text, expand, uri_filler
from mbse_runtime.ir.values import compile_value
from mbse_runtime.llm import agent as llm
from mbse_runtime.llm.config import bind_model
from mbse_runtime.llm.trace import Trace
from mbse_runtime.llm.trace import step as traced

State = Mapping[str, Any]
Text = Callable[[State], str]


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return turn(node["agent"], load, title=node["title"], node_id=node["id"])


# --- the instructions ------------------------------------------------------------------------------------------------


def persona_text(persona: Mapping[str, str] | None) -> str:
    """`Role: ...`, `Goal: ...`, `Backstory: ...` lines (blank ones left out), "" when none (trimmed)."""
    persona = persona or {}
    lines = [
        f"{label}: {str(persona.get(field, '')).strip()}"
        for field, label in (("role", "Role"), ("goal", "Goal"), ("backstory", "Backstory"))
        if str(persona.get(field, "")).strip()
    ]
    return "\n".join(lines)


def instructions(config: Mapping[str, Any], load: LoadContext, *, title: str) -> Text:
    """Instructions and persona as one text, placeholders filled (a team lead's prompt: `prompt + PERSONA`).

    The instructions come first, as they open an agent's system message.
    """
    persona = persona_text(config.get("persona"))
    text = prompt_text(config, load, title=title)
    return lambda state: "\n\n".join(part for part in (text(state), persona) if part)


def prompt_text(config: Mapping[str, Any], load: LoadContext, *, title: str) -> Text:
    raw = load.prompts(config["instructions"]) if config.get("instructions") else ""
    allocated = set(config.get("blocks") or ())  # only the blocks allocated to this agent fill its {{Block.prop}} tokens
    blocks = _blocks([b for b in load.model.get("blocks") or () if b["id"] in allocated])
    bound = config.get("instructions_from")
    from_data = compile_value(bound, load.expressions, where=f"{title}: instructions from data") if bound else None
    keys = frozenset(load.keys)

    def _norm(value: str) -> str:
        return value.replace("\r\n", "\n").replace("\r", "\n").strip()

    norm_raw = _norm(raw)

    def text(state: State) -> str:
        data = bound_text(from_data(state)) if from_data is not None else None
        if data is None or not _norm(data) or _norm(data) == norm_raw:
            return expand(raw, state, known=keys, blocks=blocks)
        return expand(data, state, known=keys)

    return text


def _blocks(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """The allocated blocks' properties by name (the first block of a name wins), for `{{Block.prop}}` tokens."""
    named: dict[str, Mapping[str, Any]] = {}
    for block in blocks:
        named.setdefault(block["name"].strip(), block["fields"])
    return named


# --- the context -----------------------------------------------------------------------------------------------------


@dataclass
class _Part:
    """One entry of the context that says something: its source label, where its text comes from and
    how it reads. `remote`: fetched from an MCP server (gathered with the others when there are several)."""

    label: str
    fetch: Callable[[State], Awaitable[str]]
    wrap: Callable[[str], str] = lambda text: text
    remote: bool = False


@dataclass
class _Context:
    system: list[_Part]
    before: list[_Part]
    after: list[_Part]
    data: Callable[[State], Any]
    data_label: str

    async def render(self, state: State) -> tuple[str, Any, str, str, list[dict[str, str]]]:
        """(system, data, request, after, labelled parts) for one turn."""
        ordered = [*self.system, *self.before, *self.after]
        remote = [part for part in ordered if part.remote]
        fetched: dict[int, str] = {}
        if len(remote) > 1:  # every MCP fetch first, together, as the generated `asyncio.gather` did
            for part, text in zip(remote, await asyncio.gather(*(part.fetch(state) for part in remote)), strict=True):
                fetched[id(part)] = text
        texts: dict[int, str] = {}
        for part in ordered:
            text = fetched[id(part)] if id(part) in fetched else await part.fetch(state)
            texts[id(part)] = part.wrap(text)
        data = self.data(state)

        def joined(parts: list[_Part]) -> str:
            return "\n\n".join(texts[id(p)] for p in parts if texts[id(p)])

        labelled = [{"role": "system", "source": p.label, "text": texts[id(p)]} for p in self.system]
        labelled += [{"role": "user", "source": p.label, "text": texts[id(p)]} for p in self.before]
        if data is not None:
            labelled.append({"role": "user", "source": self.data_label, "text": llm.user_message(data, "")})
        labelled += [{"role": "user", "source": p.label, "text": texts[id(p)]} for p in self.after]
        return joined(self.system), data, joined(self.before), joined(self.after), labelled


def context_of(config: Mapping[str, Any], load: LoadContext, *, title: str, prompt: Text) -> _Context:
    entries = list(config["context"])
    system: list[_Part] = []
    user: list[tuple[Mapping[str, Any], _Part | None]] = []
    capabilities = {c["id"]: c for c in load.model.get("capabilities") or ()}
    persona = persona_text(config.get("persona"))
    for entry in entries:
        part = None if entry["kind"] == "data" else _part(entry, load, capabilities, title=title, prompt=prompt, persona=persona)
        if entry["kind"] == "data" or entry["role"] == "user":
            user.append((entry, part))
        elif part is not None:
            system.append(part)
    first = next((i for i, (entry, _) in enumerate(user) if entry["kind"] == "data"), None)
    before = [part for _, part in (user if first is None else user[:first]) if part is not None]
    after = [part for entry, part in ([] if first is None else user[first + 1 :]) if entry["kind"] != "data" and part is not None]
    data, label = _data([e for e in entries if e["kind"] == "data"])
    return _Context(system, before, after, data, label)


def _data(entries: list[Mapping[str, Any]]) -> tuple[Callable[[State], Any], str]:
    if not entries:
        return (lambda state: None), ""
    if any("keys" not in e for e in entries):
        return dict, "Input data: all data"
    keys = tuple(dict.fromkeys(k for e in entries for k in e["keys"]))
    label = "Input data: " + ", ".join(keys) if keys else "Input data: (no data)"
    return (lambda state: {key: state.get(key) for key in keys}), label


def _role(entry: Mapping[str, Any]) -> str:
    return " (user)" if entry["role"] == "user" else ""


def _part(
    entry: Mapping[str, Any], load: LoadContext, capabilities: Mapping[str, Mapping[str, Any]], *, title: str, prompt: Text, persona: str
) -> _Part | None:
    kind = entry["kind"]
    if kind == "persona":
        if not persona:
            return None  # a persona entry says something only when there is a persona
        return _Part("persona" + _role(entry), _constant(persona))
    if kind == "instructions":
        return _Part("instructions" + _role(entry), _sync(prompt))
    source = entry.get("source") or {}
    where = f"{title}: context {kind}"
    args = {name: compile_value(ref, load.expressions, where=f"{where}.{name}") for name, ref in (entry.get("args") or {}).items()}
    shown = ", ".join(f"{name} = {_shown(ref)}" for name, ref in (entry.get("args") or {}).items())
    if "server" in source:
        server = source["server"]
        via = f" via {server}{_role(entry)}"
        if kind == "prompt":
            name = entry.get("name", "")

            async def get_prompt(state: State) -> str:
                return await mcp.mcp_get_prompt(server, name, {p: _text(value, state) for p, value in args.items()})

            return _Part(f"«prompt» {name}({shown}){via}", get_prompt, remote=True)
        uri = entry.get("uri", "").strip()
        fill = uri_filler(uri, args, normalize=_snake)

        async def read_resource(state: State) -> str:
            return await mcp.mcp_read_resource(server, fill(state))

        return _Part(f"«resource» {uri}" + (f" ({shown})" if shown else "") + via, read_resource, _header(uri), remote=True)
    capability = capabilities.get(source.get("capability", ""))
    if capability is None:
        raise ValueError(f"{where}: no capability {source.get('capability')!r} in the model")
    parameters = list((capability.get("parameters") or {}).get("properties") or {}) or list(args)
    if kind == "prompt":
        function = load.code.prompt(capability)
        name = entry.get("name") or capability["name"]
        given = entry.get("args") or {}
        shown = ", ".join(f"{p} = {_shown(given.get(p))}" for p in parameters)
        label = f"«prompt» {name}({shown}){_role(entry)}"
        return _Part(label, _local(function, parameters, args))
    if not (capability.get("parameters") or {}).get("properties") and capability.get("uri"):
        parameters = list(dict.fromkeys(_snake(m.group(1)) for m in URI_PARAMETER.finditer(capability["uri"])))
    function = load.code.resource(capability)
    uri = (entry.get("uri") or capability.get("uri") or "").strip()
    label = f"«resource» {uri}" + (f" ({shown})" if shown else "") + _role(entry)
    return _Part(label, _local(function, parameters, args), _header(uri))


def _constant(text: str) -> Callable[[State], Awaitable[str]]:
    async def constant(state: State) -> str:
        return text

    return constant


def _sync(text: Text) -> Callable[[State], Awaitable[str]]:
    async def run(state: State) -> str:
        return text(state)

    return run


def _local(
    function: Callable[..., Any],
    parameters: list[str],
    args: Mapping[str, Callable[[State], Any]],
) -> Callable[[State], Awaitable[str]]:
    """The user's resource / prompt function (sync on the step executor, or async awaited), each parameter as text."""

    async def run(state: State) -> str:
        values = {p: _text(args[p], state) if p in args else "" for p in parameters}
        return str(await context.call_fn(function, **values))

    return run


def _text(value: Callable[[State], Any], state: State) -> str:
    return str(value(state))


def _header(uri: str) -> Callable[[str], str]:
    return lambda text: f"# Resource {uri}\n" + text


def _snake(name: str) -> str:
    """Convert camelCase and separator-delimited names to snake_case."""
    out: list[str] = []
    separated = True
    for i, c in enumerate(name):
        if c.isascii() and c.isalnum():
            if c.isupper() and i > 0 and name[i - 1].islower() and not separated:
                out.append("_")
            out.append(c.lower())
            separated = False
        elif not separated:
            out.append("_")
            separated = True
    return "".join(out).strip("_")


def _shown(ref: Mapping[str, Any] | None) -> str:
    """An argument as the card shows it: its expression, its key, its constant; `?` when unbound."""
    if not ref:
        return "?"
    if ref.get("kind") == "key":
        return ref["key"] + "".join(f"[{step!r}]" for step in ref.get("path") or ())
    if ref.get("kind") == "lit":
        return json.dumps(ref.get("value"), ensure_ascii=False)
    return str(ref.get("source") or ref.get("id") or "?")


# --- the turn --------------------------------------------------------------------------------------------------------


def turn(config: Mapping[str, Any], load: LoadContext, *, title: str, node_id: str) -> StepFunction:
    """One agent turn from an `AgentConfig`: the step function of an «agent» step or an agent worker."""
    entries = config["context"]
    uses_prompt = config.get("instructions_from") is not None or any(e["kind"] == "instructions" for e in entries)
    prompt = prompt_text(config, load, title=title) if uses_prompt else (lambda state: "")
    model_from = config.get("model_from")
    model = compile_value(model_from, load.expressions, where=f"{title}: model from data") if model_from else None
    turn_context = context_of(config, load, title=title, prompt=prompt)
    tools = tool_lister(config.get("tools") or (), config.get("mcp_servers") or (), load, where=title)
    output = config["output"]
    structured = output["mode"] == "structured"
    schema: Mapping[str, Any] = (output.get("schema") or {}) if structured else {}
    first = next(iter(schema.get("properties") or {}), None)
    writes = [(w["pin"], w["key"]) for w in output.get("pins") or () if w["key"] in load.keys] if structured else []
    plain_key = None if structured else output.get("key") or None
    keys = load.keys

    async def agent(state: State) -> dict[str, Any]:
        trace = Trace.open(title, node_id, structured=structured)  # its inner steps' frame (llm/trace.py)
        if model is not None:
            bind_model(node_id, (bound_text(model(state)) or "").strip())
        system, data, request, after, parts = await turn_context.render(state)
        response = None
        if tools is not None:
            async with traced(trace, "list_tools") as finished:
                offered = [spec for spec, _ in await tools()]
                finished["tools"] = [tool.name for tool in offered]
            response = await llm.call_llm_with_tools(
                title, system, data, offered, request=request, after=after, node_id=node_id, parts=parts, trace=trace
            )
        if structured:
            async with traced(trace, "llm_schema" if tools is None else "llm_schema_draft") as finished:
                fields = await llm.call_llm_structured(
                    title, system, data, schema, request=request, after=after, draft=response or "", node_id=node_id, parts=parts
                )
                finished.update(fields=fields, stop_reason="end")  # a structured answer is complete, as an llm_call step's
            if response is None and first is not None:
                response = fields[first]  # what the requirements check
            pipeline.set_output(response)
            stepio.outputs(fields=fields)
            return {key: keys_mod.wrap_write(keys, key, fields[pin]) for pin, key in writes}
        if response is None:
            async with traced(trace, "llm_text") as finished:
                reply = await llm.call_llm_reply(title, system, data, request=request, after=after, node_id=node_id, parts=parts)
                response = reply.text
                finished.update(text=response, tool_calls=[], stop_reason=reply.ended())  # as an llm_call step reports it
        pipeline.set_output(response)
        stepio.outputs(answer=response)
        return keys_mod.write_entry(keys, plain_key, response)

    return agent
