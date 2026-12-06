# SPDX-License-Identifier: Apache-2.0
"""An activity as data: its keys, steps, control nodes, edges, routes and start nodes. The export describes each activity
with these classes and `scheduler.run_activity` runs a description.

Generated code builds these classes and the runner reads `Activity.name`, `keys`, `entries`, `max_steps` and `END`:
renaming a field, or reordering the positional ones, means changing the exporter too.

How the export describes an activity: a step is a `Node` (function, title, kind, `Retry`, `Catch` clauses); a fork, join,
merge or final is a `Control`; an entry is a start node; `(a, b)` is an edge; a decision step has a route; a try region is
a `Region`; `max_steps` is the step limit of a run. Nothing is implicit: a step has one way out and
one way in, and only a merge or a join takes several flows into one node, only a fork or a decision step sends one on
to several. `Activity` rejects a description that relies on more.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from mbse_runtime.keys import Key

END = "__end__"

ControlKind = Literal["fork", "join", "merge", "flow_final", "activity_final"]
CONTROL_KINDS: tuple[ControlKind, ...] = ("fork", "join", "merge", "flow_final", "activity_final")
StepFn = Callable[[dict[str, Any]], Any]
RouteFn = Callable[[dict[str, Any]], Any]


def _empty_routes() -> dict[str, RouteFn]:
    return {}


@dataclass(frozen=True)
class Retry:
    """A step's retry (no jitter): up to `attempts` tries in all; the wait after failed
    try n is interval x backoff^(n-1) model seconds (scaled by MBSE_TIME_SCALE, at most 128 real seconds);
    only failures that `on` names are retried ("any", a category or a class name)."""

    attempts: int
    interval: float
    backoff: float = 2.0
    on: tuple[str, ...] = ("any",)


@dataclass(frozen=True)
class RequirementCheck:
    """A <<requirement>> a step satisfies, checked by the pipeline's requirement layer after the step's work, inside its
    retry attempt, before its writes are committed.

    id / text: the requirement's id ("REQ-...") and text (the `requirement_checked` event, the stderr line, the failure).
    rule: `rule(scope) -> bool`, `scope` = `{**state, **update, "output": the step's output}` (None for a code or assign
        step; an agent's answer, the value a read / call / prompt / approval / signal wrote); a rule that raises does
        not hold.
    strict: a violation fails the step even with MBSE_REQUIREMENTS=warn (a clause or the retry names `requirement-violated`).
    """

    id: str
    text: str
    rule: Callable[[Mapping[str, Any]], Any]
    strict: bool = False


@dataclass(frozen=True)
class Catch:
    """One exception clause of a step. Clauses are tried in the order given, after the last attempt: the export lists
    the step's own exception flows first, then the try regions around it.

    types: what it catches ("any", a category or a class name; see `failures.catches`).
    goto: the handler node (a step or a control node) it continues at; END for none.
    key: the key the error dict goes to (an append key gets it as one item); None, or a key the activity does not
        have, stores nothing.
    region: for a try region's clause, the region it cancels (`Region.name`): every other flow inside it stops.
    """

    types: tuple[str, ...]
    goto: str
    key: str | None = "error"
    region: str | None = None


@dataclass(frozen=True)
class Node:
    """One step.

    name: the node name (a Python identifier); edges and routes use it.
    fn: `fn(state) -> dict | None`, sync or async. It gets a dict of the activity's keys and returns the keys it
        writes; keys the activity does not have are ignored. A sync function runs in a worker thread with the
        context copied (`scheduler.call_fn`), so it never blocks the event loop. The dict is a deep copy of the
        flow's own state: changing it in place changes nothing.
    title: the model's name of the step ("Load session"): the `step` of an error dict.
    kind: the step's own failure category ("llm", "tool", "python"): what an untagged failure of it is classed as.
    id: the model's node id (live events, approvals); "" = none (events then carry the name).
    retry / catch: see `Retry` and `Catch`.
    requirements: the <<requirement>>s the step satisfies, checked by the pipeline after its work (`RequirementCheck`).
    output_key: the key whose value a requirement rule reads as `output` (a read / call / prompt / approval / wait
        step's write key); None = the step hands its output over itself (`pipeline.set_output`: an agent) or has none.
    guard: whether a failure is tagged with this step's kind and title where it is first raised. False for the
        steps the export leaves unguarded (an <<assign>> or a router in a model with exception flows): a
        failure there that leaves a called activity is reported as the calling step's, as the export always did.
    """

    name: str
    fn: StepFn
    title: str = ""
    kind: str = "python"
    id: str = ""
    retry: Retry | None = None
    catch: tuple[Catch, ...] = ()
    guard: bool = True
    requirements: tuple[RequirementCheck, ...] = ()
    output_key: str | None = None

    @property
    def label(self) -> str:
        return self.title or self.name


@dataclass(frozen=True)
class Control:
    """A control node: a fork, join, merge or final.

    name: an identifier, unique among the activity's steps and control nodes.
    kind: "fork" (copies the flow onto every outgoing edge), "join" (waits for a flow on every incoming edge and
        continues as one), "merge" (passes each flow that arrives on), "flow_final" (ends that flow), "activity_final"
        (ends the whole run).
    id: the model's node id; "" = events use the name. title: the model's name.
    """

    name: str
    kind: str
    id: str = ""
    title: str = ""

    @property
    def label(self) -> str:
        return self.title or self.name


@dataclass(frozen=True)
class Region:
    """A try region (a SysML interruptible region): the steps and control nodes inside it. A clause with
    `Catch.region` cancels every other flow in it."""

    name: str
    nodes: frozenset[str]
    title: str = ""


@dataclass(frozen=True, eq=False)
class Activity:
    """One activity.

    name: the model's name ("Agent Loop"): live events, run paths, messages.
    keys: every key its steps see (shared keys plus its locals and parameters; see `keys.Key`); a step only ever gets
        these.
    nodes: its steps (`Node`) and control nodes (`Control`), in any order.
    edges: (source, target) pairs of node names; the target may be END. The order of a fork's edges is its branch
        order.
    routes: the routing function of each decision step: `route(state) -> node name | END` (sync or async). It runs
        after its step succeeded, on the flow's state. The step's edges are its choices (every way it can go, so joins
        and merges know their ways in); the route picks one of them, or END. A failing route, or one that chooses
        anything else, fails the step with category `routing`.
    entries: its default start nodes (steps or control nodes); each starts one flow.
    max_steps: the step limit of a run: the run fails with StepLimitError when a step would start beyond it. A step
        that starts counts one (a router too, a control node never, a retry never).
    regions: its try regions.

    Derived (read only): `by_name` (step or control node by name), `out` (a node's targets, in edge order),
    `incoming` (a node's sources, in edge order: its edges first, then the steps whose clauses go to it).

    A `ValueError` names the node when the description has an implicit fork, merge, join or decision: a step with
    two ways out (unless it decides by a route) or two ways in, a merge or join with two ways out, a final with a way
    out, a fork with none.
    """

    name: str
    keys: Mapping[str, Key]
    nodes: Sequence[Node | Control]
    edges: Sequence[tuple[str, str]] = ()
    routes: Mapping[str, RouteFn] = field(default_factory=_empty_routes)
    entries: tuple[str, ...] = ()
    max_steps: int = 50
    regions: Sequence[Region] = ()

    by_name: Mapping[str, Node | Control] = field(init=False, repr=False)
    out: Mapping[str, tuple[str, ...]] = field(init=False, repr=False)
    incoming: Mapping[str, tuple[str, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        entries = tuple(self.entries)
        regions = tuple(self.regions)
        set_ = object.__setattr__
        set_(self, "nodes", nodes)
        set_(self, "entries", entries)
        set_(self, "regions", regions)
        prefix = f"«activity» {self.name}: "

        by_name = _index_nodes(prefix, nodes)
        set_(self, "by_name", by_name)

        out, incoming = _collect_edges(prefix, self.edges, by_name)
        region_names = _validate_refs(prefix, self.routes, entries, regions, by_name)
        _collect_catch_incoming(prefix, nodes, by_name, region_names, incoming)
        _validate_topology(prefix, nodes, out, incoming, self.routes)

        set_(self, "out", {name: tuple(targets) for name, targets in out.items()})
        set_(self, "incoming", {name: tuple(sources) for name, sources in incoming.items()})


def _require_known(prefix: str, by_name: Mapping[str, Node | Control], name: str, what: str, *, end: bool = True) -> None:
    if name not in by_name and not (end and name == END):
        raise ValueError(f"{prefix}{what} names {name!r}, which is not one of its nodes")


def _index_nodes(prefix: str, nodes: tuple[Node | Control, ...]) -> dict[str, Node | Control]:
    by_name: dict[str, Node | Control] = {}
    for node in nodes:
        if node.name in by_name:
            raise ValueError(f"{prefix}two nodes are named {node.name!r}")
        if node.name == END:
            raise ValueError(f"{prefix}{END!r} is not a node name")
        if isinstance(node, Control) and node.kind not in CONTROL_KINDS:
            raise ValueError(f"{prefix}control node {node.name!r} has the unknown kind {node.kind!r}")
        by_name[node.name] = node
    return by_name


def _collect_edges(
    prefix: str,
    edges: Sequence[tuple[str, str]],
    by_name: Mapping[str, Node | Control],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    out: dict[str, list[str]] = {}
    incoming: dict[str, list[str]] = {}
    for raw_source, target in edges:
        source: Any = raw_source
        if not isinstance(source, str):
            raise ValueError(f"{prefix}an edge from {source!r}: a source is one node name (use a join)")
        _require_known(prefix, by_name, source, "an edge", end=False)
        _require_known(prefix, by_name, target, "an edge")
        out.setdefault(source, []).append(target)
        if target != END:
            incoming.setdefault(target, []).append(source)
    return out, incoming


def _validate_refs(
    prefix: str,
    routes: Mapping[str, RouteFn],
    entries: tuple[str, ...],
    regions: tuple[Region, ...],
    by_name: Mapping[str, Node | Control],
) -> set[str]:
    for name in routes:
        _require_known(prefix, by_name, name, "a route", end=False)
        if not isinstance(by_name[name], Node):
            raise ValueError(f"{prefix}a route names {name!r}, which is not a step")
    for name in entries:
        _require_known(prefix, by_name, name, "an entry", end=False)
    region_names: set[str] = set()
    for region in regions:
        if region.name in region_names:
            raise ValueError(f"{prefix}two regions are named {region.name!r}")
        region_names.add(region.name)
        for name in region.nodes:
            _require_known(prefix, by_name, name, f"region {region.name!r}", end=False)
    return region_names


def _collect_catch_incoming(
    prefix: str,
    nodes: tuple[Node | Control, ...],
    by_name: Mapping[str, Node | Control],
    region_names: set[str],
    incoming: dict[str, list[str]],
) -> None:
    # handler -> its ways in from clauses: one per step for a step's own clauses, one per try region for a region's
    # clauses (every protected step of a region carries the region's clause; the region is one way in, as the
    # checker counts it), each named by the first step (in node order) that carries it
    handlers: dict[str, dict[tuple[str, str], str]] = {}
    for node in nodes:
        if not isinstance(node, Node):
            continue
        for clause in node.catch:
            _require_known(prefix, by_name, clause.goto, f"a clause of {node.name!r}")
            if clause.region is not None and clause.region not in region_names:
                raise ValueError(f"{prefix}a clause of {node.name!r} names the region {clause.region!r}, which it does not have")
            if clause.goto != END:
                way = ("region", clause.region) if clause.region is not None else ("step", node.name)
                handlers.setdefault(clause.goto, {}).setdefault(way, node.name)
    for target, ways in handlers.items():
        incoming.setdefault(target, []).extend(ways.values())


def _validate_topology(
    prefix: str,
    nodes: tuple[Node | Control, ...],
    out: Mapping[str, list[str]],
    incoming: Mapping[str, list[str]],
    routes: Mapping[str, RouteFn],
) -> None:
    for node in nodes:
        ways_out = len(out.get(node.name, ()))
        ways_in = len(incoming.get(node.name, ()))
        if isinstance(node, Node):
            if ways_out > 1 and node.name not in routes:
                raise ValueError(
                    f"{prefix}step {node.name!r} has {ways_out} outgoing edges: use a fork to run several flows, or a router to choose one"
                )
            if ways_in > 1:
                raise ValueError(
                    f"{prefix}step {node.name!r} has {ways_in} incoming flows: "
                    "use a merge (one flow at a time) or a join (all together) in front of it"
                )
        elif node.kind == "fork":
            if ways_out < 1:
                raise ValueError(f"{prefix}fork {node.name!r} has no outgoing edge")
            if ways_in > 1:
                raise ValueError(f"{prefix}fork {node.name!r} has {ways_in} incoming flows: use a merge in front of it")
        elif node.kind in ("merge", "join"):
            if ways_out != 1:
                raise ValueError(f"{prefix}{node.kind} {node.name!r} has {ways_out} outgoing edges, it needs exactly one")
            if node.kind == "join" and ways_in < 1:
                raise ValueError(f"{prefix}join {node.name!r} has no incoming edge")
        elif ways_out:
            raise ValueError(f"{prefix}{node.kind.replace('_', ' ')} {node.name!r} has an outgoing edge")
