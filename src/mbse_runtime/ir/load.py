# SPDX-License-Identifier: Apache-2.0
"""Loading model.json: validate it, then compile it into the runtime's own description.

`load(package)` reads `<package>/model.json`, checks it against `ir/schema.json`, and builds the same `program.Manifest`
of `graph.Activity` objects that a package's own Python could build. Each step's `fn` comes from its handler
(`mbse_runtime.handlers`), bound to that step's config, so the scheduler, the pipeline and the token flow never see the
IR. What the IR leaves out on purpose is derived here, once: route functions from guarded edges, the askers and signal
waits ⚡ Fire answers, MCP commands for the package's own servers.

Every reference in the IR is an id; the runtime's graph uses node names, so ids are mapped to names here and nowhere
else.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache, partial
from importlib import resources
from typing import Any, cast

from mbse_runtime import context as run_context
from mbse_runtime import handlers as handler_registry
from mbse_runtime import mcp
from mbse_runtime.graph import END, Activity, Catch, Control, Node, Region, RequirementCheck, Retry, RouteFn, StepFn
from mbse_runtime.handlers import LoadContext
from mbse_runtime.ir.code import code_provider
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.keys import Key, table
from mbse_runtime.program import ActivityPlan, After, Every, FileChanged, Manifest, OnSignal, ResourceChanged, Trigger, Webhook
from mbse_runtime.requirements import holds, verify_requirement

HandlerBuilder = Callable[[Mapping[str, Any], LoadContext], StepFn]

IR_VERSION = 1
MODEL_FILE = "model.json"
CONTROL_KINDS = {"fork", "join", "merge", "flow_final", "activity_final"}
OUTPUT_KEY_KINDS = {"read_resource", "call_tool", "get_prompt", "approval", "wait"}  # a rule's `output` = their write key


class IrError(ValueError):
    """model.json cannot be loaded: it is not valid against the schema, or names something that does not exist."""


class PackageNotFound(IrError):
    """There is no such package on the import path."""


# --- reading and checking --------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def schema() -> dict[str, Any]:
    return json.loads((resources.files("mbse_runtime") / "ir" / "schema.json").read_text(encoding="utf-8"))


def check(model: Any, where: str = MODEL_FILE) -> None:
    """Raises IrError naming every problem (its JSON path) when `model` is not IR v1."""
    version: Any = cast(Mapping[str, Any], model).get("ir_version") if isinstance(model, Mapping) else None
    if version != IR_VERSION:
        from mbse_runtime import __version__

        raise IrError(
            f"{where} has IR version {version!r}; mbse-runtime {__version__} reads version {IR_VERSION}. "
            "Export the package again, or install the mbse-runtime its pyproject.toml asks for."
        )
    import jsonschema

    validator: Any = jsonschema.Draft202012Validator(schema())
    errors: list[Any] = sorted(validator.iter_errors(model), key=lambda e: list(e.absolute_path))
    if errors:
        lines = [f"  {e.json_path}: {_short(e)}" for e in errors[:20]]
        more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise IrError(f"{where} is not a valid model ({len(errors)} problem(s)):\n" + "\n".join(lines) + more)


def _short(error: Any) -> str:
    # a oneOf over node kinds reports every alternative; the closest one says more
    best: Any = error
    if error.context:
        exceptions_mod: Any = importlib.import_module("jsonschema.exceptions")
        best = exceptions_mod.best_match(error.context) or error
    message = str(best.message)
    return message if len(message) <= 300 else message[:300] + "…"


def package_root(package: str) -> str:
    """The folder of the package's model.json (the import package's folder)."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise PackageNotFound(f"package {package!r} was not found")
    return next(iter(spec.submodule_search_locations))


def load(package: str, *, scripted: bool = False, handlers: Mapping[str, HandlerBuilder] | None = None) -> Manifest:
    """The program of an exported package: `<package>/model.json` validated and compiled. `scripted`: user code answers
    from the dry-run answers (MBSE_CODE=scripted) and user modules (`steps/`, `capabilities/`, `hooks.py`) are never
    imported.

    Trust boundary: compiler-generated `<package>/expressions.py` IS imported even when `scripted=True` so guards and
    value bindings can evaluate; do not load untrusted packages without auditing `expressions.py` first."""
    folder = package_root(package)
    path = os.path.join(folder, MODEL_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            model = json.load(f)
    except FileNotFoundError:
        raise IrError(f"{package} has no {MODEL_FILE}: export it again") from None
    except json.JSONDecodeError as error:
        raise IrError(f"{path} is not JSON: {error}") from None
    check(model, path)
    expressions = importlib.import_module(f"{package}.expressions") if _has_module(folder, "expressions") else None
    return build(model, package=package, folder=folder, expressions=expressions, scripted=scripted, handlers=handlers)


def _has_module(folder: str, name: str) -> bool:
    return os.path.isfile(os.path.join(folder, name + ".py"))


# --- compiling -------------------------------------------------------------------------------------------------------


def build(
    model: Mapping[str, Any],
    *,
    package: str,
    folder: str,
    expressions: Any = None,
    scripted: bool = False,
    handlers: Mapping[str, HandlerBuilder] | None = None,
) -> Manifest:
    """Compiles a checked model into a Manifest. `handlers`: kind -> builder (default: the registry)."""
    registry = handlers if handlers is not None else handler_registry.HANDLERS
    root = os.path.dirname(os.path.abspath(folder))  # the folder holding pyproject.toml, mbse.toml and servers/
    code = code_provider(package, scripted)
    built: dict[str, Activity] = {}
    plans: list[ActivityPlan] = []
    for activity in model["activities"]:
        context = LoadContext(
            package=package,
            root=root,
            model=model,
            activity=activity,
            keys=_keys(activity),
            expressions=expressions,
            code=code,
            prompts=_prompt_reader(folder),
            activities=built,
        )
        built[activity["id"]] = _activity(activity, context, registry)
        plans.append(
            ActivityPlan(
                activity["name"],
                built[activity["id"]],
                module=activity["module"],
                start=_start(activity),
                triggers=tuple(_trigger(t, activity, context) for t in activity["triggers"]),
            )
        )
    return Manifest(
        model["name"],
        tuple(plans),
        root=root,
        hooks=os.path.join(folder, "hooks.py"),
        package=package,
        llm=llm_tables(model),
        mcp={key: _server(server, root) for key, server in model["mcp"].items()},
        before=(*_local_servers(model, root), *_block_checks(model, expressions)),
        askers=_askers(model),
        signal_waits=_signal_waits(model),
        offline=os.path.join(folder, "offline.json") if os.path.isfile(os.path.join(folder, "offline.json")) else None,
        plain=model["plain"],
        single=model["single"],
        requirement_line=model["requirement_line"],
    )


def _keys(activity: Mapping[str, Any]) -> dict[str, Key]:
    return table(
        Key(
            k["name"],
            k["default"],
            reducer=k["reducer"],
            window=k["window"],
            per_run=k["per_run"],
            shared=k["shared"],
            read_only=k.get("read_only", False),
        )
        for k in activity["keys"]
    )


def _prompt_reader(folder: str) -> Callable[[str], str]:
    base = os.path.realpath(folder)

    def read(path: str) -> str:
        if os.path.isabs(path):
            raise IrError(f"prompt path {path!r} must be relative to the package folder")
        target = os.path.realpath(os.path.join(base, path))
        try:
            inside = os.path.commonpath([base, target]) == base and target != base
        except ValueError:
            inside = False
        if not inside:
            raise IrError(f"prompt path {path!r} escapes the package folder")
        with open(target, encoding="utf-8", newline="") as f:
            return f.read()

    return read


def _activity(activity: Mapping[str, Any], context: LoadContext, registry: Mapping[str, HandlerBuilder]) -> Activity:
    names = {node["id"]: node["name"] for node in activity["nodes"]}
    regions = {region["id"]: region["name"] for region in activity["regions"]}
    where = activity["name"]

    def name_of(node_id: str, what: str) -> str:
        if node_id == END:
            return END
        try:
            return names[node_id]
        except KeyError:
            raise IrError(f"{where}: {what} names {node_id!r}, which is not a node of the activity") from None

    _check_keys(activity, context.keys)
    nodes: list[Node | Control] = []
    for node in activity["nodes"]:
        kind = node["kind"]
        if kind in CONTROL_KINDS:
            nodes.append(Control(node["name"], kind, id=node["id"], title=node["title"]))
            continue
        builder = registry.get(kind)
        if builder is None:
            raise IrError(f"{where}: no handler for node kind {kind!r} ({node['title']})")
        retry = node.get("retry")
        nodes.append(
            Node(
                node["name"],
                builder(node, context),
                title=node["title"],
                kind=node["category"],
                id=node["id"],
                retry=Retry(retry["attempts"], retry["interval"], retry["backoff"], tuple(retry["on"])) if retry else None,
                catch=tuple(
                    Catch(
                        tuple(c["types"]),
                        name_of(c["goto"], "a catch clause"),
                        c["key"],
                        regions[c["region"]] if c["region"] is not None else None,
                    )
                    for c in node.get("catch", ())
                ),
                guard=node["guard"],
                requirements=_requirements(node, context),
                output_key=node.get("key") if kind in OUTPUT_KEY_KINDS else None,
            )
        )
    edges = [(name_of(e["from"], "an edge"), name_of(e["to"], "an edge")) for e in activity["edges"]]
    return Activity(
        activity["name"],
        keys=context.keys,
        nodes=nodes,
        edges=edges,
        routes=_routes(activity, name_of, context),
        entries=tuple(name_of(n, "entries") for n in activity["entries"]),
        max_steps=activity["max_steps"],
        regions=tuple(
            Region(r["name"], frozenset(name_of(n, f"region {r['title']}") for n in r["nodes"]), title=r["title"])
            for r in activity["regions"]
        ),
    )


def _requirements(node: Mapping[str, Any], context: LoadContext) -> tuple[RequirementCheck, ...]:
    """The step's <<satisfy>> requirements, their rules compiled (the pipeline's requirement layer evaluates them)."""
    return tuple(
        RequirementCheck(
            r["id"], r["text"], compile_value(r["rule"], context.expressions, where=f"{node['title']}: {r['id']}"), r["strict"]
        )
        for r in node.get("requirements", ())
    )


def _block_checks(model: Mapping[str, Any], expressions: Any) -> tuple[Callable[[], None], ...]:
    """The block requirements, checked once before the first run: each rule sees the defaults of the model's keys and the
    block's own fields (they win), and no `output`."""
    checks = model["block_checks"]
    if not checks:
        return ()
    blocks = {block["id"]: block for block in model["blocks"]}
    defaults: dict[str, Any] = {}
    for activity in model["activities"]:
        for key in activity["keys"]:
            defaults.setdefault(key["name"], key["default"])
    compiled: list[tuple[Mapping[str, Any], Value, Mapping[str, Any]]] = []
    for check in checks:
        block = blocks.get(check["block"])
        if block is None:
            raise IrError(f"requirement {check['id']} constrains block {check['block']!r}, which the model does not have")
        compiled.append((check, compile_value(check["rule"], expressions, where=f"{check['id']}"), block["fields"]))

    def verify_block_requirements() -> None:
        for check, rule, fields in compiled:
            scope: dict[str, Any] = {**copy.deepcopy(defaults), **fields, "output": None}
            verify_requirement(check["id"], check["text"], holds(partial(rule, scope)))

    return (verify_block_requirements,)


def _check_keys(activity: Mapping[str, Any], keys: Mapping[str, Key]) -> None:
    """Every key a KeyRef reads is a key of the activity (so a step never reads a key its state lacks)."""
    missing: list[str] = []

    def visit(value: Any, where: str) -> None:
        if isinstance(value, Mapping):
            mapping = cast(Mapping[str, Any], value)
            if (
                mapping.get("kind") == "key"
                and isinstance(mapping.get("key"), str)
                and "value" not in mapping
                and mapping["key"] not in keys
            ):
                missing.append(f"{where}: {mapping['key']}")
            for k, v in mapping.items():
                if k != "schema":  # an output schema is data, not bindings
                    visit(v, where)
        elif isinstance(value, list):
            for item in cast(list[Any], value):
                visit(item, where)

    for node in activity["nodes"]:
        visit(node, node["title"])
    for edge in activity["edges"]:
        visit(edge, f"the flow {edge['from']} -> {edge['to']}")
    if missing:
        raise IrError(f"{activity['name']}: reads keys the activity does not have: " + "; ".join(missing))


def _routes(activity: Mapping[str, Any], name_of: Callable[[str, str], str], context: LoadContext) -> dict[str, RouteFn]:
    """A route per node with a guarded outgoing edge: the first edge (in drawing order) whose guard holds, else its
    first unguarded edge, else the end."""
    routes: dict[str, RouteFn] = {}
    by_source: dict[str, list[Mapping[str, Any]]] = {}
    for edge in activity["edges"]:
        by_source.setdefault(edge["from"], []).append(edge)
    for source, edges in by_source.items():
        if not any("guard" in e for e in edges):
            continue
        where = f"{activity['name']}: a guard after {source}"
        guarded = [
            (compile_value(e["guard"], context.expressions, where=where), name_of(e["to"], "an edge")) for e in edges if "guard" in e
        ]
        otherwise = next((name_of(e["to"], "an edge") for e in edges if "guard" not in e), END)
        routes[name_of(source, "an edge")] = _route(guarded, otherwise)
    return routes


def _route(guarded: list[tuple[Callable[..., Any], str]], otherwise: str) -> Callable[[Mapping[str, Any]], str]:
    def route(state: Mapping[str, Any]) -> str:
        for guard, target in guarded:
            if guard(state):
                return target
        return otherwise

    return route


def _start(activity: Mapping[str, Any]) -> bool | tuple[str, ...]:
    start = activity["start"]
    if isinstance(start, list):
        names = {node["id"]: node["name"] for node in activity["nodes"]}
        return tuple(names[n] for n in cast(list[str], start))
    return bool(start)


def _trigger(trigger: Mapping[str, Any], activity: Mapping[str, Any], context: LoadContext) -> Trigger:
    names = {node["id"]: node["name"] for node in activity["nodes"]}
    entry = tuple(names[n] for n in trigger["entry"]) if trigger["entry"] is not None else None
    payload_key: str | None = trigger["payload_key"]
    trigger_id: str = trigger["id"]
    label: str = trigger["label"]
    kind = trigger["kind"]
    if kind == "every":
        return Every(float(trigger["seconds"]), payload_key=payload_key, entry=entry, id=trigger_id, label=label)
    if kind == "after":
        return After(float(trigger["seconds"]), payload_key=payload_key, entry=entry, id=trigger_id, label=label)
    skip = bool(trigger.get("skip", False))
    if kind == "webhook":
        return Webhook(trigger["path"], payload_key=payload_key, entry=entry, skip=skip, id=trigger_id, label=label)
    if kind == "signal":
        return OnSignal(trigger["signal"], payload_key=payload_key, entry=entry, skip=skip, id=trigger_id, label=label)
    if kind == "file":
        return FileChanged(trigger["pattern"], payload_key=payload_key, entry=entry, skip=skip, id=trigger_id, label=label)
    if kind == "resource":
        source = trigger["source"]
        if "server" in source:
            return ResourceChanged(
                trigger["uri"], server=source["server"], payload_key=payload_key, entry=entry, skip=skip, id=trigger_id, label=label
            )
        return ResourceChanged(
            trigger["uri"],
            read=_resource_reader(source["capability"], context),
            payload_key=payload_key,
            entry=entry,
            skip=skip,
            id=trigger_id,
            label=label,
        )
    raise IrError(f"unknown trigger kind {kind!r}")  # the schema rules this out


def _resource_reader(capability_id: str, context: LoadContext) -> Callable[[Mapping[str, Any]], Any]:
    """A resource trigger on the package's own resource function: called with each URI parameter as text."""
    capability = next((c for c in context.model["capabilities"] if c["id"] == capability_id), None)
    if capability is None:
        raise IrError(f"a resource trigger names capability {capability_id!r}, which the model does not have")
    function = context.code.resource(capability)
    schema_params: Mapping[str, Any] = capability.get("parameters") or {}
    properties: Mapping[str, Any] = schema_params.get("properties") or {}
    params: list[str] = list(properties)

    def read(state: Mapping[str, Any]) -> Any:
        return function(**{p: str(state.get(p, "")) for p in params})

    return read


def _server(server: Mapping[str, Any], root: str) -> dict[str, Any]:
    """An MCP connection for McpManager.configure: a package server runs on the runtime's own interpreter."""
    if "script" in server:
        # the script imports mbse_runtime.fastmcp: the interpreter is ours, and so is the runtime it must find
        args = [os.path.join(root, server["script"])]
        return {"transport": "stdio", "command": sys.executable, "args": args, "env": mcp.server_environment()}
    return {k: server[k] for k in ("transport", "command", "args", "url") if k in server}


def _local_servers(model: Mapping[str, Any], root: str) -> tuple[Callable[[], Any], ...]:
    """What runs before the first run: the package's custom SSE servers start (MBSE_MCP=live), by `mcp.local_script`."""
    scripts = {key: os.path.join(root, server["local_script"]) for key, server in model["mcp"].items() if server.get("local_script")}
    if not scripts:
        return ()

    async def start_local_servers() -> None:
        await mcp.start_local_servers(run_context.runtime(), scripts)

    return (start_local_servers,)


def _steps(model: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for activity in model["activities"]:
        yield from activity["nodes"]


def _askers(model: Mapping[str, Any]) -> tuple[str, ...]:
    """Node ids whose questions ⚡ Fire answers: approval steps, and agents with a tool or server that asks."""
    asking_tools = {c["id"] for c in model["capabilities"] if c.get("approval")}
    asking_servers = {key for key, s in model["mcp"].items() if s.get("approval") or s.get("tool_approvals")}
    found: list[str] = []
    for node in _steps(model):
        if node["kind"] == "approval":
            found.append(node["id"])
            continue
        agents = (
            [(node["id"], node["agent"])]
            if node["kind"] == "agent"
            else [(i, c) for i, _, c in _team_agents(node)]
            if node["kind"] == "team"
            else []
        )  # a team's at any depth
        for node_id, agent in agents:
            if any(t.get("kind") == "capability" and t["id"] in asking_tools for t in agent["tools"]) or any(
                s in asking_servers for s in agent["mcp_servers"]
            ):
                found.append(node_id)
    return tuple(found)


def _signal_waits(model: Mapping[str, Any]) -> dict[str, str]:
    return {n["id"]: n["signal"] for n in _steps(model) if n["kind"] == "wait" and n["event"] == "signal"}


def llm_tables(model: Mapping[str, Any]) -> dict[str, Any] | None:
    """The LLM layer's tables (`LlmLayer.configure`), built from the agents. None = the model has no agents.

    Every table is keyed by id - agents (steps, team leads, agent workers) by node id, with `titles`
    mapping each id to the title mbse.toml names it by; tool approvals and failing tools by capability id; server
    approvals by server key (a server's id in the IR). The memory keys of the approvals map to whether the key appends."""
    if model["default_model"] is None:
        return None
    titles: dict[str, str] = {}
    agent_models: dict[str, str] = {}
    fallbacks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for node_id, title, config in _agent_configs(model):
        titles[node_id] = title
        if config.get("model"):
            agent_models[node_id] = config["model"]
        if config.get("fallbacks"):
            fallbacks[node_id] = (tuple(config["fallbacks"]["models"]), tuple(config["fallbacks"]["on"]))
    tables: dict[str, Any] = {"default_model": model["default_model"]}
    if titles:
        tables["titles"] = titles
    if agent_models:
        tables["agent_models"] = dict(sorted(agent_models.items()))
    if fallbacks:
        tables["fallbacks"] = fallbacks
    tool_approvals = {c["id"]: _rule(c["approval"]) for c in model["capabilities"] if c.get("approval")}
    for server in model["mcp"].values():
        per_tool: Mapping[str, Mapping[str, Any]] = server.get("tool_approvals") or {}
        for tool_name, rule in per_tool.items():
            tool_approvals.setdefault(tool_name, _rule(rule))
    server_approvals = {key: _rule(s["approval"]) for key, s in model["mcp"].items() if s.get("approval")}
    if tool_approvals:
        tables["tool_approvals"] = tool_approvals
    if server_approvals:
        tables["server_approvals"] = server_approvals
    failing = tuple(
        dict.fromkeys(
            [
                *(c["id"] for c in model["capabilities"] if c.get("fails_step")),
                *(tool_name for server in model["mcp"].values() for tool_name in (server.get("failing_tools") or ())),
            ]
        )
    )
    if failing:
        tables["failing_tools"] = failing
    reducers = {k["name"]: k["reducer"] for activity in model["activities"] for k in activity["keys"]}
    memory = {
        rule[2]: reducers[rule[2]] == "append" for rule in (*tool_approvals.values(), *server_approvals.values()) if rule[2] in reducers
    }
    if memory:
        tables["memory_keys"] = memory
    return tables


def _agent_configs(model: Mapping[str, Any]) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """(node id, title, AgentConfig) of every agent turn: agent steps, team leads, a team's agent workers and the
    leads and workers of a team that is a worker, at any depth (what model.Agents held)."""
    for node in _steps(model):
        if node["kind"] == "agent":
            yield node["id"], node["title"], node["agent"]
        elif node["kind"] == "team":
            yield from _team_agents(node)


def _team_agents(team: Mapping[str, Any]) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    yield team["id"], team["title"], team["lead"]
    for worker in team["workers"]:
        if worker["kind"] == "agent":
            yield worker["id"], worker["title"], worker["agent"]
        elif worker["kind"] == "team":
            yield from _team_agents(worker)


def _rule(approval: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str]:
    """An ApprovalRule as the gate's (mode, allowlist globs, memory key)."""
    return approval["mode"], tuple(approval["allow"]), approval["memory_key"] or ""
