# SPDX-License-Identifier: Apache-2.0
"""Loading model.json: validate it, then compile it into the runtime's own description.

`load(package)` reads `<package>/model.json`, checks it against `ir/schema.json`, and builds the same `program.Manifest`
of `graph.Activity` objects that a package's own Python could build. Each step's `fn` comes from its handler
(`mbse_runtime.handlers`), bound to that step's config, so the scheduler, the pipeline and the token flow never see the
IR. What the IR leaves out on purpose is derived here, once: route functions from guarded edges, the askers and signal
waits the `fire` command handles, MCP commands for the package's own servers.

Every reference in the IR is an id; the runtime's graph uses node names, so ids are mapped to names here and nowhere
else.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import lru_cache, partial
from importlib import resources
from typing import Any, cast

from mbse_runtime import context as run_context
from mbse_runtime import handlers as handler_registry
from mbse_runtime import interface, launch, mcp, stepio, usercode
from mbse_runtime.graph import END, Activity, Catch, Control, Node, PatchBaseline, RequirementCheck, Retry, RouteFn, StepFn
from mbse_runtime.handlers import LoadContext
from mbse_runtime.handlers.llm_call import fallbacks as call_fallbacks
from mbse_runtime.handlers.llm_call import model_choice
from mbse_runtime.handlers.tool_call import uses_handles
from mbse_runtime.ir import regions as ir_regions
from mbse_runtime.ir.code import code_provider
from mbse_runtime.ir.text import PLACEHOLDER, value_text
from mbse_runtime.ir.values import Value, compile_value
from mbse_runtime.keys import Key, init_order, table
from mbse_runtime.llm.config import PROVIDER_FAILURES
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
    registry = handlers if handlers is not None else handler_registry.HandlerRegistry()
    model = resolve_values(model, folder)
    _reject_reserved_names(model)
    _check_coverage(model)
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
            keys=_keys(activity, expressions),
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
    tables = llm_tables(model)
    return Manifest(
        model["name"],
        tuple(plans),
        root=root,
        hooks=os.path.join(folder, "hooks.py"),
        package=package,
        llm=tables,
        gate=None if tables is not None else gate_tables(model),
        mcp={key: _server(key, server, root) for key, server in model["mcp"].items()},
        before=(*_local_servers(model, root), *_block_checks(model, expressions)),
        askers=_askers(model),
        signal_waits=_signal_waits(model),
        offline=os.path.join(folder, "offline.json") if os.path.isfile(os.path.join(folder, "offline.json")) else None,
        plain=model["plain"],
        single=model["single"],
        requirement_line=model["requirement_line"],
    )


def _keys(activity: Mapping[str, Any], expressions: Any = None) -> dict[str, Key]:
    return table(
        Key(
            k["name"],
            k["default"],
            reducer=k["reducer"],
            window=k["window"],
            per_run=k["per_run"],
            shared=k["shared"],
            read_only=k.get("read_only", False),
            initial=_initial(activity, k, expressions),
        )
        for k in activity["keys"]
    )


def _initial(activity: Mapping[str, Any], key: Mapping[str, Any], expressions: Any) -> Value | None:
    """A key's initial value (`Key.initial`, SysML `:=`), compiled: only on a local key (not shared, not read_only: a run
    or a caller gives those their value) whose default is null (one start value)."""
    ref = key.get("initial")
    if ref is None:
        return None
    where = f"{activity['name']}: key {key['name']}"
    if key["default"] is not None:
        raise IrError(f"{where} has a default and an initial value: give it one start value (its default is null)")
    if key["shared"] or key.get("read_only", False):
        raise IrError(f"{where}: only a local key has an initial value (it is {'shared' if key['shared'] else 'read_only'})")
    return compile_value(ref, expressions, where=f"{where}: initial")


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


# --- prompt files and record_from_keys named_in: resolved once, on the loader's copy of the model ----------------------


def resolve_values(model: Mapping[str, Any], folder: str) -> Mapping[str, Any]:
    """The model with every `prompt_file` ValueRef replaced by a `lit` of its text (read once, here; the path must name an
    existing file inside `prompts/`) and every `record_from_keys` `named_in` by the `keys` it names (the `{{key}}` tokens
    of the text that are keys of the activity, in the activity's key order). The caller's model is never changed; a model
    that uses neither is returned as it is."""
    used = json.dumps(model)
    if '"prompt_file"' not in used and '"named_in"' not in used:
        return model
    read = _prompt_reader(folder)
    prompts = os.path.realpath(os.path.join(folder, "prompts"))

    def text_of(ref: Mapping[str, Any], where: str) -> str:
        if ref.get("kind") == "lit" and isinstance(ref.get("value"), str):
            return ref["value"]
        if ref.get("kind") != "prompt_file":
            raise IrError(f"{where}: record_from_keys named_in needs a prompt_file or a constant text")
        path = str(ref["path"])
        target = os.path.realpath(os.path.join(folder, path))
        try:
            inside = not os.path.isabs(path) and os.path.commonpath([prompts, target]) == prompts and target != prompts
        except ValueError:
            inside = False
        if not inside:
            raise IrError(f"{where}: prompt_file {path!r} is not inside the package's prompts folder")
        try:
            return read(path)
        except OSError:
            raise IrError(f"{where}: prompt_file {path!r} does not exist") from None

    def walk(value: Any, where: str, keys: Sequence[str]) -> Any:
        if isinstance(value, list):
            return [walk(item, where, keys) for item in cast(list[Any], value)]
        if not isinstance(value, Mapping):
            return value
        node = cast(Mapping[str, Any], value)
        if node.get("kind") == "prompt_file" and "path" in node:
            return {"kind": "lit", "value": text_of(node, where)}
        if node.get("kind") == "record_from_keys" and "named_in" in node:
            named = {m.group(1) for m in PLACEHOLDER.finditer(text_of(node["named_in"], where))}
            return {"kind": "record_from_keys", "keys": [{"kind": "key", "key": k} for k in keys if k in named]}
        return {k: (v if k == "schema" else walk(v, where, keys)) for k, v in node.items()}

    activities: list[dict[str, Any]] = []
    for activity in model["activities"]:
        keys = [k["name"] for k in activity["keys"]]
        changed = dict(activity)
        changed["nodes"] = [walk(node, node["title"], keys) for node in activity["nodes"]]
        changed["keys"] = [
            {**key, "initial": walk(key["initial"], f"key {key['name']}", keys)} if "initial" in key else key for key in activity["keys"]
        ]
        for field in ("edges", "triggers", "regions"):
            changed[field] = walk(activity[field], activity["name"], keys)
        activities.append(changed)
    return {**model, "activities": activities}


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

    def catch_of(clause: Mapping[str, Any]) -> Catch:
        region = clause["region"]
        return Catch(
            tuple(clause["types"]),
            name_of(clause["goto"], "a catch clause"),
            clause["key"],
            regions[region] if region is not None else None,
        )

    _check_keys(activity, context.keys)
    _check_frame(activity, context.keys)
    try:
        key_order = init_order(activity["keys"])
    except ValueError as error:
        raise IrError(f"{where}: {error}") from None
    ir_regions.check_parallel_writes(activity, context.model, context.keys)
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
        function = builder(node, context)
        nodes.append(
            Node(
                node["name"],
                function,
                title=node["title"],
                kind=node["category"],
                id=node["id"],
                retry=Retry(retry["attempts"], retry["interval"], retry["backoff"], tuple(retry["on"])) if retry else None,
                catch=tuple(catch_of(c) for c in node.get("catch", ())),
                guard=node["guard"],
                requirements=_requirements(node, context),
                output_key=node.get("key") if kind in OUTPUT_KEY_KINDS else None,
                reads_only=handler_registry.is_reads_only(function) and not has_expression(node),
                decision=kind == "router",
                effect=_effect_of(registry, kind, node, context),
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
            ir_regions.parse(r, name_of=name_of, catch_of=catch_of, expressions=context.expressions, where=where)
            for r in activity["regions"]
        ),
        acts_as_one_step=bool(activity.get("acts_as_one_step", False)),
        answer=activity.get("answer") if activity.get("acts_as_one_step", False) else None,
        init_order=key_order,
        baselines=_baselines(activity, context),
    )


def _reject_reserved_names(model: Mapping[str, Any]) -> None:
    """`<name>__baselines` is the drift guard's store entry of activity `<name>`: no activity may take that name."""
    names = {str(a["name"]) for a in model["activities"]}
    for name in sorted(names):
        if f"{name}__baselines" in names:
            raise IrError(
                f"activity '{name}__baselines' clashes with '{name}': the suffix '__baselines' is reserved "
                "for the stale-fix guard of an activity's saved state; rename one of them"
            )


def _baseline_entry(key: str, node_id: str, title: str, raw: str, kind: str) -> PatchBaseline:
    text = usercode.normalize_code(raw) if kind == "code" else raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return PatchBaseline(key, node_id, title, text, digest, "instructions" if kind == "instructions" else "code")


def _plain_key_name(ref: Any, keys: Mapping[str, Key]) -> str | None:
    if isinstance(ref, Mapping):
        mapping = cast(Mapping[str, Any], ref)
        if mapping.get("kind") == "key":
            key = str(mapping["key"])
            return key if key in keys else None
    return None


def _record_node_baseline(
    node: Mapping[str, Any],
    context: LoadContext,
    found: dict[str, PatchBaseline],
    referenced_caps: set[str],
) -> None:
    kind = node["kind"]
    if kind == "code":
        patch = node.get("patch")
        if isinstance(patch, Mapping):
            patch_map = cast(Mapping[str, Any], patch)
            if (key := _plain_key_name(patch_map.get("value"), context.keys)) is not None:
                found.setdefault(key, _baseline_entry(key, str(node["id"]), str(node["title"]), str(node.get("source", "")), "code"))
    elif kind == "agent":
        agent: Mapping[str, Any] = cast(Mapping[str, Any], node["agent"]) if isinstance(node.get("agent"), Mapping) else {}
        if (key := _plain_key_name(agent.get("instructions_from"), context.keys)) is not None:
            instructions_path = agent.get("instructions")
            raw = context.prompts(str(instructions_path)) if instructions_path else ""
            found.setdefault(key, _baseline_entry(key, str(node["id"]), str(node["title"]), raw, "instructions"))
        tools = agent.get("tools")
        if isinstance(tools, Sequence) and not isinstance(tools, (str, bytes)):
            for tool_ref in cast(Sequence[Any], tools):
                if isinstance(tool_ref, Mapping):
                    ref_map = cast(Mapping[str, Any], tool_ref)
                    if ref_map.get("kind") == "capability" and "id" in ref_map:
                        referenced_caps.add(str(ref_map["id"]))
    elif kind == "call_tool":
        source = node.get("source")
        if isinstance(source, Mapping):
            source_map = cast(Mapping[str, Any], source)
            if "capability" in source_map:
                referenced_caps.add(str(source_map["capability"]))


def _baselines(activity: Mapping[str, Any], context: LoadContext) -> dict[str, PatchBaseline]:
    """Model baselines for plain-key code patches and agent instructions bound in this activity."""
    found: dict[str, PatchBaseline] = {}
    referenced_caps: set[str] = set()
    for node in activity["nodes"]:
        _record_node_baseline(node, context, found, referenced_caps)
    if referenced_caps:
        for capability in context.model.get("capabilities") or ():
            if capability.get("id") not in referenced_caps or capability.get("kind") != "tool":
                continue
            patch = capability.get("patch")
            if isinstance(patch, Mapping):
                patch_map = cast(Mapping[str, Any], patch)
                if (key := _plain_key_name(patch_map.get("value"), context.keys)) is not None:
                    found.setdefault(
                        key,
                        _baseline_entry(key, str(capability["id"]), str(capability["name"]), str(capability.get("source", "")), "code"),
                    )
    return found


FRAME_REFUSED = ("agent", "team")  # their turns are not frames of their own yet: not supported inside a frame


def _check_frame(activity: Mapping[str, Any], keys: Mapping[str, Key]) -> None:
    """An activity that acts as one step: its `answer` names one of its keys, and it has no `agent` or `team` step
    (their turns do not nest inside a frame yet)."""
    answer = activity.get("answer")
    if answer is not None and answer not in keys:
        raise IrError(f"{activity['name']}: answer names {answer!r}, which is not a key of the activity")
    if not activity.get("acts_as_one_step", False):
        return
    for node in activity["nodes"]:
        if node["kind"] in FRAME_REFUSED:
            raise IrError(
                f"{activity['name']}: step {node['title']!r} is an {node['kind']} step, which is not supported inside an activity "
                "that acts as one step yet"
            )


def has_expression(value: object) -> bool:
    """Whether a ValueRef of kind `expr` is anywhere in `value` (a node's IR object), nested ones included: an expression
    is user code and gets the state itself, so a step that holds one is run on a copy of the state."""
    if isinstance(value, dict):
        fields = cast("dict[str, object]", value)
        return fields.get("kind") == "expr" or any(has_expression(item) for item in fields.values())
    if isinstance(value, (list, tuple)):
        return any(has_expression(item) for item in cast("Sequence[object]", value))
    return False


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
    for region in activity["regions"]:
        visit(region, f"region {region['title']}")
    for key in activity["keys"]:
        visit(key.get("initial"), f"key {key['name']}'s initial value")
    if missing:
        raise IrError(f"{activity['name']}: reads keys the activity does not have: " + "; ".join(missing))
    for trigger in activity["triggers"]:
        given = trigger.get("payload_key")
        if given is not None and given in keys and keys[given].initial is not None:
            raise IrError(
                f"{activity['name']}: trigger {trigger['label']} writes its payload to {given!r}, which starts at its initial value"
            )


def _effect_of(
    registry: Mapping[str, HandlerBuilder], kind: str, node: Mapping[str, Any] | None = None, context: LoadContext | None = None
) -> str | None:
    """What a step of `kind` does outside the run: the model's declaration on the step, else on the capability a `call_tool`
    step uses, else the registry's, else the built-in table's."""
    if node is not None:
        declared = node.get("effect")
        if declared is None and context is not None and kind == "call_tool":
            source = cast("Mapping[str, Any]", node.get("source") or {})
            capability = next((c for c in context.model["capabilities"] if c["id"] == source.get("capability")), None)
            declared = capability.get("effect") if capability is not None else None
        if declared is not None:
            return str(declared)
    effect_of = getattr(registry, "effect_of", None)
    return effect_of(kind) if effect_of is not None else handler_registry.EFFECTS.get(kind)


def _routes(activity: Mapping[str, Any], name_of: Callable[[str, str], str], context: LoadContext) -> dict[str, RouteFn]:
    """A route per node with a guarded outgoing edge: the first edge (in drawing order) whose guard holds, else its
    first unguarded edge, else the end."""
    routes: dict[str, RouteFn] = {}
    by_source: dict[str, list[Mapping[str, Any]]] = {}
    titles = {node["id"]: node["title"] for node in activity["nodes"]}
    for edge in activity["edges"]:
        by_source.setdefault(edge["from"], []).append(edge)
    for source, edges in by_source.items():
        if not any("guard" in e for e in edges):
            continue
        where = f"{activity['name']}: a guard after {source}"
        guarded = [
            (
                compile_value(e["guard"], context.expressions, where=where),
                name_of(e["to"], "an edge"),
                GuardReading(titles.get(e["to"], ""), e["guard"]),
            )
            for e in edges
            if "guard" in e
        ]
        otherwise = next((name_of(e["to"], "an edge") for e in edges if "guard" not in e), END)
        label = next((titles.get(e["to"], "") for e in edges if "guard" not in e), "end")
        routes[name_of(source, "an edge")] = guarded_route(guarded, otherwise, label)
    return routes


class GuardReading:
    """What a route reports of one guard (`stepio`): where it leads, its source text and the keys it reads."""

    def __init__(self, to: str, guard: Mapping[str, Any]) -> None:
        self.to = to
        self.source = guard.get("source")
        self.reads: list[str] = _reads_of(guard)


def _reads_of(guard: Mapping[str, Any]) -> list[str]:
    """The keys a guard's ValueRef reads: its `reads` metadata, or the key of a key read."""
    reads = guard.get("reads")
    if isinstance(reads, list):
        return [str(name) for name in cast(list[Any], reads)]
    return [str(guard["key"])] if guard.get("kind") == "key" else []


def guarded_route(
    guarded: list[tuple[Callable[..., Any], str, GuardReading]], otherwise: str, otherwise_label: str
) -> Callable[[Mapping[str, Any]], str]:
    def route(state: Mapping[str, Any]) -> str:
        seen: list[dict[str, Any]] | None = [] if stepio.recording() else None
        chosen = otherwise
        shown: str | None = None  # None until the route decided (a guard may raise first)
        try:
            for guard, target, reading in guarded:
                held = bool(guard(state))
                if seen is not None:
                    seen.append(
                        {"to": reading.to, "source": reading.source, "held": held, "reads": {key: state.get(key) for key in reading.reads}}
                    )
                if held:
                    chosen, shown = target, reading.to
                    break
            else:
                shown = otherwise_label
        finally:
            if seen is not None:  # also when a guard raised: the guards evaluated so far
                stepio.outputs(route={"chosen": shown, "guards": seen})
        return chosen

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
        return function(**{p: value_text(state.get(p, "")) for p in params})

    return read


def _server(key: str, server: Mapping[str, Any], root: str) -> dict[str, Any]:
    """An MCP connection for McpManager.configure: a package server runs on the runtime's own interpreter. Its launch
    settings (`env`, `env_from`, `headers_from`, `timeouts`) travel as they are written: names are read only when the
    server starts (`launch`). Its stored `interface` is checked here and travels with it."""
    try:
        launch.check(key, server)
    except launch.LaunchError as error:
        raise IrError(str(error)) from None
    try:
        interface.check(key, server)
    except interface.InterfaceError as error:
        raise IrError(str(error)) from None
    connection: dict[str, Any]
    if "script" in server:
        # the script imports mbse_runtime.fastmcp: the interpreter is ours, and so is the runtime it must find
        args = [os.path.join(root, server["script"])]
        connection = {"transport": "stdio", "command": sys.executable, "args": args, "launch_env": mcp.server_environment()}
    else:
        connection = {k: server[k] for k in ("transport", "command", "args", "url") if k in server}
        if server.get("local_script"):  # started by `mcp.start_local_servers`, on our interpreter too
            connection["launch_env"] = mcp.server_environment()
    connection.update({k: server[k] for k in ("env", "env_from", "headers_from", "timeouts", "interface") if k in server})
    return connection


def _local_servers(model: Mapping[str, Any], root: str) -> tuple[Callable[[], Any], ...]:
    """What runs before the first run: the package's custom HTTP servers (SSE or Streamable HTTP) start (MBSE_MCP=live), by `mcp.local_script`."""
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
    """Node ids whose pending questions the `fire` command can answer: approval steps, agents with a tool or server that asks,
    `call_tool` steps with a tool handle when any tool or server of the model asks (the handle is data: any of them may
    come), and direct `call_tool` steps whose own tool has a rule that asks."""
    asking_tools = {c["id"] for c in model["capabilities"] if c.get("approval")}
    asking_servers = {key for key, s in model["mcp"].items() if s.get("approval") or s.get("tool_approvals")}
    found: list[str] = []
    frames = _asking_frames(model, bool(asking_tools or asking_servers), model)
    for node_id, _ in _frame_callers(model):
        if node_id in frames:
            found.append(node_id)  # the step an activity that acts as one step with a tool call acts as
    for node in _steps(model):
        if node["kind"] == "approval" or (node["kind"] == "call_tool" and _asks(node, model, asking_tools, asking_servers)):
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


def _asks(node: Mapping[str, Any], model: Mapping[str, Any], asking_tools: set[str], asking_servers: set[str]) -> bool:
    """Whether a `call_tool` step can ask a person: the handle form when any tool or server of the model asks; the direct
    form when its own tool's rule does (a capability's, else the server's per-tool rule, else the server's)."""
    if uses_handles(node):
        return bool(asking_tools or asking_servers)
    source = node.get("source")
    if source is None:
        return False
    if "capability" in source:
        return source["capability"] in asking_tools
    server: Mapping[str, Any] = model["mcp"].get(source["server"]) or {}
    per_tool: Mapping[str, Any] = server.get("tool_approvals") or {}
    return bool(per_tool.get(node["tool"]) or server.get("approval"))


def _asking_frames(model: Mapping[str, Any], asks: bool, whole: Mapping[str, Any]) -> set[str]:
    """The ids of the call steps (and call workers) whose activity acts as one step and reaches a `call_tool` step that can
    ask - one with a tool handle when any tool or server of the model asks (`asks`), or a direct one whose own tool does -
    directly or through nested frames."""
    asking_tools = {c["id"] for c in model["capabilities"] if c.get("approval")}
    asking_servers = {key for key, s in model["mcp"].items() if s.get("approval") or s.get("tool_approvals")}
    frames = {a["id"]: a for a in model["activities"] if a.get("acts_as_one_step", False)}
    asking = {
        aid
        for aid, a in frames.items()
        if any(n["kind"] == "call_tool" and _asks(n, whole, asking_tools, asking_servers) for n in a["nodes"])
    }
    if not asking:
        return set()
    while True:
        added = {
            aid
            for aid, a in frames.items()
            if aid not in asking and any(n["kind"] == "call" and n.get("activity") in asking for n in a["nodes"])
        }
        if not added:
            break
        asking |= added

    def named(node: Mapping[str, Any]) -> Iterator[str]:
        if node["kind"] == "call" and node.get("activity") in asking:
            yield node["id"]
        elif node["kind"] == "team":
            for worker in node["workers"]:
                yield from named(worker)

    return {found for step in _steps(model) for found in named(step)}


def _check_coverage(model: Mapping[str, Any]) -> None:
    """A `call_tool` step that names an approval step (`covered_by`) names an «approval» step of its own activity, and
    is the direct form (a tool handle is data: the question cannot be shown to cover it)."""
    for activity in model["activities"]:
        kinds = {n["id"]: n["kind"] for n in activity["nodes"]}
        for node in activity["nodes"]:
            covered = node.get("covered_by") if node["kind"] == "call_tool" else None
            if covered is None:
                continue
            if uses_handles(node):
                raise IrError(f"{node['title']}: covered_by belongs to a call_tool step that names its tool, not one with a tool handle")
            if kinds.get(covered["approval"]) != "approval":
                raise IrError(f"{node['title']}: covered_by names {covered['approval']!r}, which is no approval step of the activity")


def _signal_waits(model: Mapping[str, Any]) -> dict[str, str]:
    return {n["id"]: n["signal"] for n in _steps(model) if n["kind"] == "wait" and n["event"] == "signal"}


def llm_tables(model: Mapping[str, Any]) -> dict[str, Any] | None:
    """The LLM layer's tables (`LlmLayer.configure`), built from the agents and the `llm_call` steps. None = the model
    has neither, nor a step that lists or calls tools by handle.

    Every table is keyed by id - agents (steps, team leads, agent workers) and `llm_call` steps by node id, with `titles`
    mapping each id to the title mbse.toml names it by; tool approvals and failing tools by capability id; server
    approvals by server key (a server's id in the IR); a server's own per-tool approvals and failing tools by server
    key, then tool name (the same tool name on two servers keeps two rules). The memory keys of the approvals map to
    whether the key appends. An `llm_call` step's constant model and fallback models are its own, as an agent's are."""
    calls = [node for node in _steps(model) if node["kind"] == "llm_call"]
    handled = any(node["kind"] == "list_tools" or (node["kind"] == "call_tool" and uses_handles(node)) for node in _steps(model))
    if model["default_model"] is None and not calls and not handled:
        return None
    titles, agent_models, fallbacks = _models(model, calls)
    tables: dict[str, Any] = {"default_model": model["default_model"]} if model["default_model"] is not None else {}
    if titles:
        tables["titles"] = titles
    if agent_models:
        tables["agent_models"] = dict(sorted(agent_models.items()))
    if fallbacks:
        tables["fallbacks"] = fallbacks
    tables.update(_call_settings(model))
    tables.update(gate_tables(model) or {})
    return tables


def gate_tables(model: Mapping[str, Any]) -> dict[str, Any] | None:
    """The tool gate's tables (`LlmLayer.configure_gate`): the rules of the capabilities and servers (`tool_approvals`,
    `server_approvals`, `server_tool_approvals`), the tools whose failure fails the step, and the approval memory keys
    (to whether the key appends). None = the model has no rule and no such tool."""
    tables: dict[str, Any] = {}
    tool_approvals = {c["id"]: _rule(c["approval"]) for c in model["capabilities"] if c.get("approval")}
    server_tool_approvals: dict[str, dict[str, tuple[str, tuple[str, ...], str]]] = {}
    for key, server in model["mcp"].items():
        per_tool: Mapping[str, Mapping[str, Any]] = server.get("tool_approvals") or {}
        if per_tool:
            server_tool_approvals[key] = {tool_name: _rule(rule) for tool_name, rule in per_tool.items()}
    server_approvals = {key: _rule(s["approval"]) for key, s in model["mcp"].items() if s.get("approval")}
    if tool_approvals:
        tables["tool_approvals"] = tool_approvals
    if server_tool_approvals:
        tables["server_tool_approvals"] = server_tool_approvals
    if server_approvals:
        tables["server_approvals"] = server_approvals
    failing = tuple(c["id"] for c in model["capabilities"] if c.get("fails_step"))
    server_failing = {key: tuple(dict.fromkeys(s["failing_tools"])) for key, s in model["mcp"].items() if s.get("failing_tools")}
    if failing:
        tables["failing_tools"] = failing
    if server_failing:
        tables["server_failing_tools"] = server_failing
    reducers = {k["name"]: k["reducer"] for activity in model["activities"] for k in activity["keys"]}
    memory = {
        rule[2]: reducers[rule[2]] == "append"
        for rule in (
            *tool_approvals.values(),
            *server_approvals.values(),
            *(rule for rules in server_tool_approvals.values() for rule in rules.values()),
        )
        if rule[2] in reducers
    }
    if memory:
        tables["memory_keys"] = memory
    return tables or None


def _models(
    model: Mapping[str, Any], calls: list[Mapping[str, Any]]
) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    """(titles, own models, fallbacks) of the agents and the `llm_call` steps, by node id."""
    titles: dict[str, str] = {}
    agent_models: dict[str, str] = {}
    fallbacks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for node_id, title, config in _agent_configs(model):
        titles[node_id] = title
        if config.get("model"):
            agent_models[node_id] = config["model"]
        if config.get("fallbacks"):
            fallbacks[node_id] = (tuple(config["fallbacks"]["models"]), tuple(config["fallbacks"]["on"]))
    for node_id, title in _frame_callers(model):  # mbse.toml names the step an activity that acts as one step acts as
        titles[node_id] = title
    for node in calls:
        titles[node["id"]] = node["title"]
        own = model_choice(node.get("model")).own
        if own:
            agent_models[node["id"]] = own
        chain = call_fallbacks(node)
        if chain is not None:
            fallbacks[node["id"]] = (chain[0], chain[1] if chain[1] is not None else PROVIDER_FAILURES)
    return titles, agent_models, fallbacks


def _frame_callers(model: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """(node id, title) of every `call` step and call worker whose activity acts as one step."""
    frames = {a["id"] for a in model["activities"] if a.get("acts_as_one_step", False)}
    if not frames:
        return

    def walk(node: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
        if node["kind"] == "call" and node.get("activity") in frames:
            yield node["id"], node["title"]
        elif node["kind"] == "team":
            for worker in node["workers"]:
                yield from walk(worker)

    for step in _steps(model):
        yield from walk(step)


def _call_settings(model: Mapping[str, Any]) -> dict[str, Any]:
    """The per-agent call settings tables (rounds, output tokens, timeout, strict, provider options) of the agent steps
    and team workers that set them; a team lead's own calls do not read them."""
    leads = _lead_ids(model)
    fields = (
        ("agent_rounds", "max_rounds"),
        ("agent_max_tokens", "max_output_tokens"),
        ("agent_timeout", "timeout_s"),
        ("agent_strict", "strict_schema"),
        ("agent_extra", "provider_options"),
    )
    found: dict[str, dict[str, Any]] = {}
    for node_id, _, config in _agent_configs(model):
        for table_name, field_name in fields:
            if node_id not in leads and config.get(field_name) is not None:
                found.setdefault(table_name, {})[node_id] = config[field_name]
    return {name: dict(sorted(found[name].items())) for name, _ in fields if name in found}


def _lead_ids(model: Mapping[str, Any]) -> set[str]:
    """The node ids of the team steps (a lead has its team's id), at any depth."""
    found: set[str] = set()

    def walk(team: Mapping[str, Any]) -> None:
        found.add(team["id"])
        for worker in team["workers"]:
            if worker["kind"] == "team":
                walk(worker)

    for node in _steps(model):
        if node["kind"] == "team":
            walk(node)
    return found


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
