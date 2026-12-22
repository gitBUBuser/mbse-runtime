# SPDX-License-Identifier: Apache-2.0
"""The regions of an activity in model.json: try, loop and for_each regions (`graph.Region`; loops.py runs the loops
and for_each regions).

    {"id": "r_loop", "name": "loop", "title": "Tool loop", "nodes": ["n_merge", "n_call", "n_route"],
     "loop": {"head": "n_merge", "max_rounds": {"kind": "key", "key": "max_rounds"},
              "when_rounds_run_out": {"kind": "lit", "value": "return_last"}, "round_key": "round"},
     "catch": [{"types": ["rounds-exhausted"], "goto": "n_give_up", "key": "error", "region": null}]}

    {"id": "r_each", "name": "tool_calls", "title": "Tool calls", "nodes": ["n_tool"],
     "for_each": {"items": {"kind": "key", "key": "calls"}, "parallel": false, "item_key": "call", "index_key": null,
                  "locals": [], "results": [{"key": "messages", "param": "message"}]}}

A region with neither `loop` nor `for_each` is a try region, as before (it has no clauses of its own: they are on its
steps). `loop.head` is a node id; `max_rounds`, `when_rounds_run_out`, `items` and `concurrency` are ValueRefs, read
when a flow enters; every other field is static. An absent field and null mean the same.

`parse` builds one region; `check_parallel_writes` is the load-time half of the parallel for_each rule (the scheduler's
`loops.Regions.check_write` is the run-time half): a step inside a parallel for_each may write a plain key (reducer
"last") only when it is one of the item's own keys (`item_key`, `index_key`, `locals`, of that for_each or of one inside
it around the step), since its items run side by side. What a step writes comes from `WRITES`, one entry per node kind
of the schema; a kind whose writes the model does not tell (a `code` step in the state form, a `team`) is refused there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mbse_runtime.graph import END, Catch, ForEach, ForEachResult, Loop, Region
from mbse_runtime.handlers.tool_call import uses_handles
from mbse_runtime.ir.values import compile_value


def parse(
    region: Mapping[str, Any],
    *,
    name_of: Callable[[str, str], str],
    catch_of: Callable[[Mapping[str, Any]], Catch],
    expressions: Any = None,
    where: str = "",
) -> Region:
    """One region of an activity as a `graph.Region` (node ids mapped to names by `name_of`, clauses built by
    `catch_of`, ValueRefs compiled against `expressions`). `where` names the activity in error messages."""
    title = region["title"]
    at = f"{where}: region {title}" if where else f"region {title}"

    def value(ref: Any, slot: str) -> Any:
        return None if ref is None else compile_value(ref, expressions, where=f"{at}: {slot}")

    loop: Loop | None = None
    spec: Mapping[str, Any] | None = region.get("loop")
    if spec is not None:
        loop = Loop(
            name_of(spec["head"], f"region {title}'s loop head"),
            max_rounds=value(spec.get("max_rounds"), "loop.max_rounds"),
            when_rounds_run_out=value(spec.get("when_rounds_run_out"), "loop.when_rounds_run_out"),
            round_key=spec.get("round_key"),
        )
    for_each: ForEach | None = None
    spec = region.get("for_each")
    if spec is not None:
        results: Sequence[Mapping[str, Any]] = spec.get("results") or ()
        own: Sequence[str] = spec.get("locals") or ()
        for_each = ForEach(
            value(spec["items"], "for_each.items"),
            parallel=bool(spec["parallel"]),
            concurrency=value(spec.get("concurrency"), "for_each.concurrency"),
            item_key=spec.get("item_key"),
            index_key=spec.get("index_key"),
            locals=tuple(str(name) for name in own),
            results=tuple(ForEachResult(str(result["key"]), str(result["param"])) for result in results),
        )
    clauses: Sequence[Mapping[str, Any]] = region.get("catch") or ()
    return Region(
        region["name"],
        frozenset(name_of(node, f"region {title}") for node in region["nodes"]),
        title=title,
        loop=loop,
        for_each=for_each,
        catch=tuple(catch_of(clause) for clause in clauses),
        id=region["id"],
    )


# --- what a step writes ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Writing:
    """What the writes of a step depend on beyond the step itself: `memory`, the "allow always" memory keys of the
    model's approvals (a step that runs tools through the approval gate may add to any of them), `capability_memory` and
    `server_memory`, the one memory key of the rule a direct call's own tool has (a capability's by id; a server's tool by
    (server key, tool name), else (server key, None)), and `shared`, the shared key names of each activity by id (what a
    call may change)."""

    memory: tuple[str, ...] = ()
    shared: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    capability_memory: Mapping[str, str] = field(default_factory=dict[str, str])
    server_memory: Mapping[tuple[str, str | None], str] = field(default_factory=dict[tuple[str, str | None], str])

    @staticmethod
    def of(model: Mapping[str, Any]) -> Writing:
        servers: Mapping[str, Mapping[str, Any]] = model.get("mcp") or {}
        capabilities: Sequence[Mapping[str, Any]] = model.get("capabilities") or ()
        rules: list[Mapping[str, Any]] = [c["approval"] for c in capabilities if c.get("approval")]
        server_memory: dict[tuple[str, str | None], str] = {}
        for key, server in servers.items():
            if server.get("approval"):
                rules.append(server["approval"])
                if server["approval"].get("memory_key"):
                    server_memory[(key, None)] = str(server["approval"]["memory_key"])
            per_tool: Mapping[str, Mapping[str, Any]] = server.get("tool_approvals") or {}
            rules.extend(per_tool.values())
            server_memory.update(
                {(key, name): str(rule.get("memory_key") or "") for name, rule in per_tool.items()}
            )  # "": its own rule keeps none
        capability_memory = {str(c["id"]): key for c in capabilities if (key := _memory_key(c.get("approval")))}
        memory = tuple(sorted({str(rule["memory_key"]) for rule in rules if rule.get("memory_key")}))
        activities: Sequence[Mapping[str, Any]] = model.get("activities") or ()
        shared = {str(a["id"]): tuple(str(k["name"]) for k in a["keys"] if k["shared"]) for a in activities}
        return Writing(memory, shared, capability_memory, server_memory)

    def memory_of(self, source: Mapping[str, Any] | None, tool: str) -> tuple[str, ...]:
        """The memory key a direct call's own rule remembers "allow always" in (none: no rule, or one without a key)."""
        if source is None:
            return ()
        if "capability" in source:
            found = self.capability_memory.get(str(source["capability"]))
        else:
            server = str(source["server"])
            found = self.server_memory[(server, tool)] if (server, tool) in self.server_memory else self.server_memory.get((server, None))
        return (found,) if found else ()


Writes = Callable[[Mapping[str, Any], Writing], tuple[str, ...] | None]


def _memory_key(rule: Mapping[str, Any] | None) -> str:
    """The key an approval rule remembers "allow always" in ("" when it has none)."""
    return str(rule.get("memory_key") or "") if rule else ""


def _keys_of(entries: Any) -> tuple[str, ...]:
    """The `key` of each entry (results, outputs, pins, lines)."""
    found: Sequence[Mapping[str, Any]] = entries or ()
    return tuple(str(entry["key"]) for entry in found)


def _nothing(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    return ()


def _key(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    key = node.get("key")
    return (str(key),) if key else ()


def _results(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    return _keys_of(node.get("results"))


def _assign(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    return _keys_of(node.get("lines"))


def _code(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...] | None:
    return None if node.get("form") == "state" else _keys_of(node.get("outputs"))


def _agent(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    config: Mapping[str, Any] = node["agent"]
    output: Mapping[str, Any] = config.get("output") or {}
    written = _keys_of(output.get("pins")) if output.get("mode") == "structured" else _key(output, writing)
    gated = config.get("tools") or config.get("mcp_servers")
    return (*written, *writing.memory) if gated else written


def _call_tool(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    if uses_handles(node):
        return (*_results(node, writing), *writing.memory)
    return (*_key(node, writing), *writing.memory_of(node.get("source"), str(node.get("tool", ""))))  # only its own rule's key


def _call(node: Mapping[str, Any], writing: Writing) -> tuple[str, ...]:
    callee = node.get("activity")
    if callee is None:
        return ()  # nothing to call: the step writes nothing
    return (*_results(node, writing), *writing.shared.get(str(callee), ()))


def _unknown(node: Mapping[str, Any], writing: Writing) -> None:
    return None


WRITES: Mapping[str, Writes] = {
    "fork": _nothing,
    "join": _nothing,
    "merge": _nothing,
    "flow_final": _nothing,
    "activity_final": _nothing,
    "router": _nothing,
    "pass": _nothing,
    "raise": _nothing,
    "send_signal": _nothing,
    "agent": _agent,
    "assign": _assign,
    "code": _code,  # the state form: None
    "approval": _key,
    "read_resource": _key,
    "get_prompt": _key,
    "wait": _key,
    "call_tool": _call_tool,
    "call": _call,
    "team": _unknown,  # its workers write what their own settings say, in rounds the lead decides
    "llm_call": _results,
    "list_tools": _results,
}
"""Node kind -> `writes(node, writing)`: the keys a step of that kind may write (its result keys, what a call may
change, the approvals' memory keys), or None when the model does not tell. A step's clause keys come on top
(`check_parallel_writes`). Every node kind of the schema has an entry."""


# --- the parallel for_each rule --------------------------------------------------------------------------------------


def check_parallel_writes(activity: Mapping[str, Any], model: Mapping[str, Any], keys: Mapping[str, Any]) -> None:
    """Raises IrError when a step inside a parallel for_each may write a plain key that is not one of the item's own
    keys (`keys`: the activity's `keys.Key` table by name; a key it lacks is never written)."""
    from mbse_runtime.ir.load import IrError  # load imports this module

    regions: Sequence[Mapping[str, Any]] = activity.get("regions") or ()
    nodes: Sequence[Mapping[str, Any]] = activity["nodes"]
    by_id = {str(node["id"]): node for node in nodes}
    writing = Writing.of(model)
    problems: list[str] = []
    for region in regions:
        spec: Mapping[str, Any] | None = region.get("for_each")
        if spec is not None and spec["parallel"]:
            problems.extend(_problems(region, regions, by_id, writing, keys))
    if problems:
        raise IrError(f"{activity['name']}: " + "; ".join(dict.fromkeys(problems)))


def _problems(
    region: Mapping[str, Any],
    regions: Sequence[Mapping[str, Any]],
    by_id: Mapping[str, Mapping[str, Any]],
    writing: Writing,
    keys: Mapping[str, Any],
) -> list[str]:
    """The plain keys the steps and the regions inside the parallel for_each `region` may write in an item, other than
    the item's own, and its steps whose writes the model does not tell."""
    body = _ids(region)
    inside = [r for r in regions if r is not region and _ids(r) < body]
    problems: list[str] = []
    for node_id in (str(node) for node in region["nodes"]):
        node = by_id.get(node_id)
        if node is None:
            continue
        found = _step_writes(node, writing, body)
        if found is None:
            problems.append(_unknown_writes(node, region))
            continue
        own = _own_at(region, inside, {node_id})
        problems.extend(_plain(node["title"], name, region) for name in found if _is_plain(keys, name) and name not in own)
    for nested in inside:  # what the regions inside write in the item: a loop's round, a for_each's results, clause keys
        own = _own_at(region, inside, _ids(nested), exclude=nested)
        what = f"region {nested['title']}"
        problems.extend(_plain(what, name, region) for name in _region_writes(nested, body) if _is_plain(keys, name) and name not in own)
    return problems


def _own_at(
    region: Mapping[str, Any], inside: Sequence[Mapping[str, Any]], ids: set[str], exclude: Mapping[str, Any] | None = None
) -> set[str]:
    """The item's own keys where the nodes `ids` run: those of the for_each `region` and of the for_each regions inside
    it around them (`inside`, but `exclude`)."""
    around = [r for r in inside if r is not exclude and ids <= _ids(r)]
    return _own(region).union(*(_own(r) for r in around))


def _step_writes(node: Mapping[str, Any], writing: Writing, body: set[str]) -> tuple[str, ...] | None:
    """What a step inside a for_each's body may write in its item: `WRITES`, then the keys of its clauses whose handler
    stays in the item (a handler outside it stops the other items, so its key is the one write)."""
    writes = WRITES.get(str(node["kind"]), _unknown)(node, writing)
    if writes is None:
        return None
    return (*writes, *_clause_keys(node.get("catch"), body))


def _clause_keys(clauses: Any, body: set[str]) -> tuple[str, ...]:
    found: Sequence[Mapping[str, Any]] = clauses or ()
    return tuple(str(c["key"]) for c in found if c.get("key") and (c["goto"] == END or str(c["goto"]) in body))


def _region_writes(region: Mapping[str, Any], body: set[str]) -> tuple[str, ...]:
    loop: Mapping[str, Any] = region.get("loop") or {}
    spec: Mapping[str, Any] = region.get("for_each") or {}
    round_key = loop.get("round_key")
    return (*((str(round_key),) if round_key else ()), *_keys_of(spec.get("results")), *_clause_keys(region.get("catch"), body))


def _ids(region: Mapping[str, Any]) -> set[str]:
    nodes: Sequence[Any] = region["nodes"]
    return {str(node) for node in nodes}


def _own(region: Mapping[str, Any]) -> set[str]:
    spec: Mapping[str, Any] = region.get("for_each") or {}
    own: Sequence[str] = spec.get("locals") or ()
    return {str(name) for name in (spec.get("item_key"), spec.get("index_key"), *own) if name}


def _is_plain(keys: Mapping[str, Any], name: str) -> bool:
    key = keys.get(name)
    return key is not None and getattr(key, "reducer", "last") == "last"


def _plain(what: str, name: str, region: Mapping[str, Any]) -> str:
    return (
        f"{what} writes {name!r}, a plain key, inside the parallel for_each {region['title']}: its items run side by side, "
        "so the key would keep whichever item wrote last. Give the key a reducer (append or merge), or make it one of "
        "the for_each's own keys (item_key, index_key, locals)"
    )


def _unknown_writes(node: Mapping[str, Any], region: Mapping[str, Any]) -> str:
    kind = "a code step in the state form" if node["kind"] == "code" else f"a {node['kind']} step"
    return (
        f"{node['title']} is {kind} inside the parallel for_each {region['title']}: the model does not tell which keys it "
        "writes, so its items could overwrite each other's. Run the for_each one item at a time (parallel false), or "
        "move the step out of it"
    )
