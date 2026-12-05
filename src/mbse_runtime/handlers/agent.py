# SPDX-License-Identifier: Apache-2.0
"""«agent»: one LLM turn, compiled once from an `AgentConfig`.

In order:
1. the instructions (`prompts/<activity>/<step>.md`): `{{key}}` tokens of the activity's keys filled one after the other,
   then `{{Block.prop}}` tokens with the block's value as Python `str()`; instructions from data (`instructions_from`)
   replace them when they give a non-blank text, and then every `{{key}}` of the activity is filled in one pass;
2. a model from data (`model_from`): `bind_model(<node id>, text.strip())` ("" = its own);
3. the context (every agent has an explicit list): system = the non-data entries with role system,
   user = role user plus data, split at the first data entry into the text before and after the data. Several MCP
   fetches are gathered first (system, before, after), one is awaited where it is rendered; the user's own resource /
   prompt functions run one after the other in a worker thread. Parts that say nothing are left out; parts join with a
   blank line; a resource part is `# Resource <uri template>\\n<text>`. Data: none -> no data section; an entry
   without keys -> the whole state; else those keys (the activity's key order), a missing one as null;
4. the tools: capability tools (the code provider's `tool`), activities as tools, then the MCP servers' tools;
5. the model call: plain, structured, with tools, or with tools then structured (the draft);
6. the writes: the answer to the plain key, or each pin's field to its key (an append key gets one item); the
   answer for the requirement checks goes to `pipeline.set_output` (structured without tools: the first field).

Interfaces for the team handler: `turn(config, load, title=, node_id=)` (an agent worker's turn) and
`instructions(config, load, title=)` (a lead's persona and instructions as one text).
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mbse_runtime import compose, context, mcp, pipeline
from mbse_runtime.handlers import LoadContext, StepFunction
from mbse_runtime.handlers.capability import capability_tool
from mbse_runtime.ir.text import PLACEHOLDER, block_references, filler
from mbse_runtime.ir.values import compile_value
from mbse_runtime.llm import agent as llm
from mbse_runtime.llm.config import bind_model
from mbse_runtime.toolspec import ToolSpec, check_arguments

State = Mapping[str, Any]
Text = Callable[[State], str]
URI_PARAMETER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def build(node: Mapping[str, Any], load: LoadContext) -> StepFunction:
    return turn(node["agent"], load, title=node["title"], node_id=node["id"])


# --- the instructions ------------------------------------------------------------------------------------------------


def persona_text(persona: Mapping[str, str] | None) -> str:
    """`Role: ...`, `Goal: ...`, `Backstory: ...` lines (blank ones left out), "" when none (Teams.Persona, trimmed)."""
    persona = persona or {}
    lines = [
        f"{label}: {str(persona.get(field, '')).strip()}"
        for field, label in (("role", "Role"), ("goal", "Goal"), ("backstory", "Backstory"))
        if str(persona.get(field, "")).strip()
    ]
    return "\n".join(lines)


def instructions(config: Mapping[str, Any], load: LoadContext, *, title: str) -> Text:
    """Persona and instructions as one text, placeholders filled (a team lead's prompt: `PERSONA + prompt`)."""
    persona = persona_text(config.get("persona"))
    head = persona + "\n\n" if persona else ""
    text = _instructions(config, load, title=title)
    return lambda state: head + text(state)


def _instructions(config: Mapping[str, Any], load: LoadContext, *, title: str) -> Text:
    raw = load.prompts(config["instructions"]) if config.get("instructions") else ""
    fill = filler(raw, load.keys)
    allocated = set(config.get("blocks") or ())  # only the blocks allocated to this agent fill its {{Block.prop}} tokens
    blocks = _block_fills(raw, [b for b in load.model.get("blocks") or () if b["id"] in allocated])
    bound = config.get("instructions_from")
    from_data = compile_value(bound, load.expressions, where=f"{title}: instructions from data") if bound else None
    if not blocks and from_data is None:
        return fill
    keys = frozenset(load.keys)

    def text(state: State) -> str:
        prompt = fill(state)
        for token, value in blocks:
            prompt = prompt.replace(token, value)
        if from_data is not None:
            prompt = bound_text(from_data(state)) or prompt
            prompt = PLACEHOLDER.sub(lambda m: str(state.get(m.group(1), "")) if m.group(1) in keys else m.group(0), prompt)
        return prompt

    return text


def bound_text(value: Any) -> str | None:
    """A definition from data: its text, or None (the step's own) for nothing or a blank text (`_bound_text`)."""
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text if text.strip() else None


def _block_fills(text: str, blocks: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Each distinct `{{Block.prop}}` token whose block (by name, else ignoring case) has that property, with the value
    as Python's `str()` renders it (`True`, `1200.0`, `['a']`); other tokens stay as they are."""
    fills: list[tuple[str, str]] = []
    for token, name, prop in block_references(text):
        if any(token == seen for seen, _ in fills):
            continue
        block = next((b for b in blocks if b["name"].strip() == name), None) or next(
            (b for b in blocks if b["name"].strip().casefold() == name.casefold()), None
        )
        if block is not None and prop in block["fields"]:
            fills.append((token, str(block["fields"][prop])))
    return fills


# --- the context -----------------------------------------------------------------------------------------------------


@dataclass
class _Part:
    """One entry of the context that says something: its label (the Run Log's source), where its text comes from and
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


def _context(config: Mapping[str, Any], load: LoadContext, *, title: str, prompt: Text) -> _Context:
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
        return (lambda state: dict(state)), "Input data: all data"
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
        fill = _uri_filler(uri, args)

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
    """The user's resource / prompt function, in a worker thread, each parameter as text ("" when unbound)."""

    async def run(state: State) -> str:
        values = {p: _text(args[p], state) if p in args else "" for p in parameters}
        return str(await asyncio.to_thread(function, **values))

    return run


def _text(value: Callable[[State], Any], state: State) -> str:
    return str(value(state))


def _header(uri: str) -> Callable[[str], str]:
    return lambda text: f"# Resource {uri}\n" + text


def _uri_filler(uri: str, args: Mapping[str, Callable[[State], Any]]) -> Text:
    """A resource URI with each `{p}` that names an argument (or its snake_case does) filled with its text; any other
    `{x}` stays as it is (AgentContext.UriSegments)."""

    def fill(state: State) -> str:
        def one(match: re.Match[str]) -> str:
            raw = match.group(1)
            name = raw if raw in args else _snake(raw)
            return _text(args[name], state) if name in args else match.group(0)

        return URI_PARAMETER.sub(one, uri)

    return fill


def _snake(name: str) -> str:
    """`ContextItem.ToSnakeCase`: camelCase and separators to snake_case."""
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


# --- the tools -------------------------------------------------------------------------------------------------------


def activity_tool(entry: Mapping[str, Any], load: LoadContext) -> ToolSpec:
    """An activity an agent calls as a tool: the call runs on the agent's run state (`as_tool`); one
    output comes back as its text, any other number as a JSON object."""
    parameters = dict(entry["parameters"])
    defaults = {name: prop["default"] for name, prop in (parameters.get("properties") or {}).items() if "default" in prop}
    inputs, outputs = list(entry["inputs"]), list(entry["outputs"])
    activity_id = entry["activity"]
    max_depth, recursive = int(entry.get("max_depth") or 0), bool(entry.get("recursive", False))

    async def run(args: dict[str, Any]) -> str:
        args = check_arguments(args, parameters)
        values = {name: args[name] if name in args else copy.deepcopy(defaults.get(name)) for name in inputs}
        _, final = await compose.call(
            lambda: load.activities[activity_id], context.run_state(), args=values, max_depth=max_depth, recursive=recursive, as_tool=True
        )
        if len(outputs) == 1:
            return str(final.get(outputs[0]))
        return json.dumps({name: final.get(name) for name in outputs}, ensure_ascii=False, default=str)

    return ToolSpec(entry["name"], entry["description"], parameters, run)


def _tools(config: Mapping[str, Any], load: LoadContext) -> Callable[[], Awaitable[list[ToolSpec]]] | None:
    """The agent's tools, in order: its capability and activity tools, then its MCP servers' (None: it has none)."""
    refs = list(config.get("tools") or ())
    servers: list[str] = list(config.get("mcp_servers") or ())
    if not refs and not servers:
        return None
    capabilities = {c["id"]: c for c in load.model.get("capabilities") or ()}
    specs: list[ToolSpec] = []
    for ref in refs:
        if ref["kind"] == "activity":
            specs.append(activity_tool(ref, load))
            continue
        capability = capabilities.get(ref["id"])
        if capability is None:
            raise ValueError(f"an agent's tool names capability {ref['id']!r}, which the model does not have")
        spec = capability_tool(capability, load)
        spec.metadata = {**(spec.metadata or {}), "mbse_tool": capability["id"]}  # its approval rule's key
        specs.append(spec)

    async def tools() -> list[ToolSpec]:
        return [*specs, *(await mcp.load_mcp_tools(servers))] if servers else list(specs)

    return tools


# --- the turn --------------------------------------------------------------------------------------------------------


def turn(config: Mapping[str, Any], load: LoadContext, *, title: str, node_id: str) -> StepFunction:
    """One agent turn from an `AgentConfig`: the step function of an «agent» step or an agent worker."""
    entries = config["context"]
    uses_prompt = config.get("instructions_from") is not None or any(e["kind"] == "instructions" for e in entries)
    prompt = _instructions(config, load, title=title) if uses_prompt else (lambda state: "")
    model_from = config.get("model_from")
    model = compile_value(model_from, load.expressions, where=f"{title}: model from data") if model_from else None
    turn_context = _context(config, load, title=title, prompt=prompt)
    tools = _tools(config, load)
    output = config["output"]
    structured = output["mode"] == "structured"
    schema: Mapping[str, Any] = (output.get("schema") or {}) if structured else {}
    first = next(iter(schema.get("properties") or {}), None)
    writes = (
        [(w["pin"], w["key"], _appends(load, w["key"])) for w in output.get("pins") or () if w["key"] in load.keys] if structured else []
    )
    plain_key = None if structured else output.get("key") or None
    plain_append = plain_key is not None and _appends(load, plain_key)

    async def agent(state: State) -> dict[str, Any]:
        if model is not None:
            bind_model(node_id, (bound_text(model(state)) or "").strip())
        system, data, request, after, parts = await turn_context.render(state)
        response = None
        if tools is not None:
            response = await llm.call_llm_with_tools(
                title, system, data, await tools(), request=request, after=after, node_id=node_id, parts=parts
            )
        if structured:
            fields = await llm.call_llm_structured(
                title, system, data, schema, request=request, after=after, draft=response or "", node_id=node_id, parts=parts
            )
            if response is None and first is not None:
                response = fields[first]  # what the requirements check
            pipeline.set_output(response)
            return {key: [fields[pin]] if append else fields[pin] for pin, key, append in writes}
        if response is None:
            response = await llm.call_llm(title, system, data, request=request, after=after, node_id=node_id, parts=parts)
        pipeline.set_output(response)
        if plain_key is None:
            return {}
        return {plain_key: [response] if plain_append else response}

    return agent


def _appends(load: LoadContext, key: str) -> bool:
    found = load.keys.get(key)
    return found is not None and found.reducer == "append"
