# SPDX-License-Identifier: Apache-2.0
"""An activity as data: its keys, steps, control nodes, edges, routes and start nodes. The export describes each activity
with these classes and `scheduler.run_activity` runs a description.

Generated code builds these classes and the runner reads `Activity.name`, `keys`, `entries`, `max_steps` and `END`:
renaming a field, or reordering the positional ones, means changing the exporter too.

How the export describes an activity: a step is a `Node` (function, title, kind, `Retry`, `Catch` clauses); a fork, join,
merge or final is a `Control`; an entry is a start node; `(a, b)` is an edge; a decision step has a route; a try, loop or
for_each region is a `Region` (`Loop`, `ForEach`); `max_steps` is the step limit of a run. Nothing is implicit: a step has one way out and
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
class PatchBaseline:
    """The model's baseline source or instructions for a key that overrides a step or tool definition."""

    key: str
    node_id: str
    title: str
    text: str
    sha256: str
    kind: Literal["code", "instructions"] = "code"


def _empty_baselines() -> dict[str, PatchBaseline]:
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
    reads_only: the step function never changes, nor hands to user code, a value of the state it is given, so the
        pipeline runs it on the token's state itself and copies its update instead (`pipeline.work`); the loader sets it
        (`handlers.reads_only`). Default False: the step gets a deep copy.
    decision: a router (it only decides where the flow goes): inside a frame (`Activity.acts_as_one_step`) it reports
        no events.
    guard: whether a failure is tagged with this step's kind and title where it is first raised. False for the
        steps the export leaves unguarded (an <<assign>> or a router in a model with exception flows): a
        failure there that leaves a called activity is reported as the calling step's, as the export always did.
    effect: what the step does outside the run, reported on its `node_finished` (`stepio`): "pure" (only computes),
        "read" (reads from outside the run; safe to repeat), "write" (can change things outside the run) or "wait"
        (waits for a person, a signal or time); None = not stated (a composite step, a step written in Python).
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
    reads_only: bool = False
    decision: bool = False
    effect: str | None = None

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
class Loop:
    """What makes a region a loop (`Region.loop`; loops.py runs it): its body repeats, one round after the other.

    head: the merge at the loop's entry. Every way into the loop goes to it; an edge from inside the loop to it is a
        back edge (another round). Edges that leave the region are its way out (its exit condition: their guards).
    max_rounds: the most rounds, an int >= 1, or `fn(state) -> int`; read when a flow enters. None = 10
        (`llm/defaults.MAX_ROUNDS`).
    when_rounds_run_out: what happens when the flow goes back after the last round, "fail" (RoundsExhausted) or
        "return_last" (a warning, and the flow leaves the loop as the last round left it), or `fn(state) -> str`;
        read when a flow enters. None = "fail".
    round_key: a plain key set to the round number (from 1) as each round starts; None = none.
    """

    head: str
    max_rounds: Any = None
    when_rounds_run_out: Any = None
    round_key: str | None = None


@dataclass(frozen=True)
class ForEachResult:
    """A for_each's output: `key` gets the list, in item order, of each item's last value of its own key `param`
    (an append key gets the items appended)."""

    key: str
    param: str


@dataclass(frozen=True)
class ForEach:
    """What makes a region a for_each (`Region.for_each`; loops.py runs it): its body runs once per item of a list.

    items: the list (or `fn(state) -> list`), read when a flow enters; None (the value) = no items.
    parallel: the items run side by side (their writes replayed in item order); False = one after the other, each
        item going on from where the one before ended.
    concurrency: parallel only: how many items run at once, an int >= 1 or `fn(state) -> int`; None = all (also
        capped by limits.map_concurrency).
    item_key / index_key: plain keys that get the item and its index (from 0) as the item starts; None = none.
    locals: more of the item's own plain keys, set to their defaults as each item starts.
    results: the outputs (`ForEachResult`), written when the last item ended.
    The item's own keys (item_key, index_key, locals) belong to the item: after the for_each they hold what they held
    before it, and in a parallel for_each only they may be plain keys a step writes.
    """

    items: Any
    parallel: bool = False
    concurrency: Any = None
    item_key: str | None = None
    index_key: str | None = None
    locals: tuple[str, ...] = ()
    results: tuple[ForEachResult, ...] = ()

    @property
    def own(self) -> frozenset[str]:
        """The item's own keys."""
        return frozenset(name for name in (self.item_key, self.index_key, *self.locals) if name)


@dataclass(frozen=True)
class Region:
    """A region of an activity: the steps and control nodes inside it.

    By default a try region (a SysML interruptible region): a clause with `Catch.region` cancels every other flow in
    it. With `loop` a loop, with `for_each` a for_each (loops.py): its body repeats, and each round or item is a place
    of the flows inside (`context.Place`). Regions nest or stay apart; a loop's or for_each's name is a path segment,
    so no node has it.

    catch: a loop's or for_each's own clauses, for its own failures (rounds that run out, a value it reads that is
        wrong), tried in order as a step's are: its own exception flows first, then the try regions around it. A
        try region has none (its clauses are on its steps).
    id: the model's id of the region ("" = events use its name).
    """

    name: str
    nodes: frozenset[str]
    title: str = ""
    loop: Loop | None = None
    for_each: ForEach | None = None
    catch: tuple[Catch, ...] = ()
    id: str = ""

    @property
    def label(self) -> str:
        return self.title or self.name

    @property
    def repeats(self) -> bool:
        """A loop or a for_each (not a try region)."""
        return self.loop is not None or self.for_each is not None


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
        that starts counts one (a router too, a control node never, a retry never), in every round of a loop and every
        item of a for_each; a region itself never counts.
    regions: its try, loop and for_each regions.
    acts_as_one_step: a call of this activity is a frame, not a nested run: its body acts as the calling step (its title,
        models, budgets, approvals and dry-run answers are the caller's), and its steps report as inner steps of that
        step (`context.ActingFrame`). answer: with it, the key whose final value is the answer the calling step's
        requirements check (`pipeline.set_output`).

    Derived (read only): `by_name` (step or control node by name), `out` (a node's targets, in edge order),
    `incoming` (a node's sources, in edge order: its edges first, then the steps whose clauses go to it, then the
    regions whose clauses go to it), `scopes` (a node inside loop or for_each regions: those regions, outermost
    first), `around` (a region: the loop and for_each regions around it, outermost first) and `gates` (a loop or
    for_each: its ways in and out, `Gate`).

    A `ValueError` names the node when the description has an implicit fork, merge, join or decision: a step with
    two ways out (unless it decides by a route) or two ways in, a merge or join with two ways out, a final with a way
    out, a fork with none. It names the region when a loop or for_each is not one block: regions that overlap, a way
    into a loop that is not its head, a for_each entered at two nodes, a region left to two nodes, keys it names that
    the activity does not have (or that are not plain keys where it needs them).
    """

    name: str
    keys: Mapping[str, Key]
    nodes: Sequence[Node | Control]
    edges: Sequence[tuple[str, str]] = ()
    routes: Mapping[str, RouteFn] = field(default_factory=_empty_routes)
    entries: tuple[str, ...] = ()
    max_steps: int = 50
    regions: Sequence[Region] = ()
    acts_as_one_step: bool = False
    answer: str | None = None
    init_order: tuple[str, ...] = ()
    baselines: Mapping[str, PatchBaseline] = field(default_factory=_empty_baselines)

    by_name: Mapping[str, Node | Control] = field(init=False, repr=False)
    out: Mapping[str, tuple[str, ...]] = field(init=False, repr=False)
    incoming: Mapping[str, tuple[str, ...]] = field(init=False, repr=False)
    scopes: Mapping[str, tuple[Region, ...]] = field(init=False, repr=False)
    around: Mapping[str, tuple[Region, ...]] = field(init=False, repr=False)
    gates: Mapping[str, Gate] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        entries = tuple(self.entries)
        regions = tuple(self.regions)
        set_ = object.__setattr__
        set_(self, "nodes", nodes)
        set_(self, "entries", entries)
        set_(self, "regions", regions)
        set_(self, "init_order", tuple(self.init_order))
        prefix = f"«activity» {self.name}: "

        by_name = _index_nodes(prefix, nodes)
        set_(self, "by_name", by_name)

        out, incoming = _collect_edges(prefix, self.edges, by_name)
        region_names = _validate_refs(prefix, self.routes, entries, regions, by_name)
        _collect_catch_incoming(prefix, nodes, by_name, region_names, incoming, regions)
        _validate_topology(prefix, nodes, out, incoming, self.routes)

        set_(self, "out", {name: tuple(targets) for name, targets in out.items()})
        set_(self, "incoming", {name: tuple(sources) for name, sources in incoming.items()})
        scopes, around, gates = _scope_regions(prefix, self.keys, nodes, regions, by_name, out, entries)
        set_(self, "scopes", scopes)
        set_(self, "around", around)
        set_(self, "gates", gates)


@dataclass(frozen=True)
class Gate:
    """A loop's or for_each's ways in and out (`Activity.gates`): `entry` (a loop's head, a for_each body's first node;
    None when nothing enters), `exit` (the node its flows leave to; END when they leave to none) and `source` (the
    node inside it whose edge leaves to `exit`; None when none does)."""

    entry: str | None
    exit: str
    source: str | None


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
    regions: tuple[Region, ...] = (),
) -> None:
    # handler -> its ways in from clauses: one per step for a step's own clauses, one per try region for a region's
    # clauses (every protected step of a region carries the region's clause; the region is one way in, as the
    # checker counts it), each named by the first step (in node order) that carries it; then one per loop or
    # for_each whose own clause goes to it, named by the region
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
    for region in regions:
        for clause in region.catch:
            _require_known(prefix, by_name, clause.goto, f"a clause of region {region.name!r}")
            if clause.region is not None and clause.region not in region_names:
                raise ValueError(f"{prefix}a clause of region {region.name!r} names the region {clause.region!r}, which it does not have")
            if clause.goto != END:
                way = ("region", clause.region) if clause.region is not None else ("own", region.name)
                handlers.setdefault(clause.goto, {}).setdefault(way, region.name)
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


# --- loop and for_each regions ---------------------------------------------------------------------------------------

Way = tuple[frozenset[str] | None, str, str]  # (where it comes from: nodes, None for a start node; target; text)


def _scope_regions(
    prefix: str,
    keys: Mapping[str, Key],
    nodes: tuple[Node | Control, ...],
    regions: tuple[Region, ...],
    by_name: Mapping[str, Node | Control],
    out: Mapping[str, list[str]],
    entries: tuple[str, ...],
) -> tuple[dict[str, tuple[Region, ...]], dict[str, tuple[Region, ...]], dict[str, Gate]]:
    """Checks the loop and for_each regions as blocks and derives `scopes`, `around` and `gates` (`Activity`)."""
    for region in regions:
        if region.loop is not None and region.for_each is not None:
            raise ValueError(f"{prefix}region {region.name!r} is both a loop and a for_each")
        if region.catch and not region.repeats:
            raise ValueError(f"{prefix}try region {region.name!r} has clauses of its own: a try region's clauses are on its steps")
    blocks = [region for region in regions if region.repeats]
    if not blocks:
        return {}, {}, {}
    for region in blocks:
        _check_nesting(prefix, region, regions, by_name)
        _check_keys(prefix, region, keys)

    def outermost_first(found: list[Region]) -> tuple[Region, ...]:
        return tuple(sorted(found, key=lambda region: -len(region.nodes)))  # nested regions are smaller

    scopes = {name: outermost_first([r for r in blocks if name in r.nodes]) for name in by_name}
    around = {region.name: outermost_first([r for r in blocks if r is not region and region.nodes <= r.nodes]) for region in regions}
    ways = _ways(nodes, regions, out, entries)
    gates = {region.name: _gate(prefix, region, ways, by_name) for region in blocks}
    return {name: found for name, found in scopes.items() if found}, around, gates


def _what(region: Region) -> str:
    return f"loop {region.name!r}" if region.loop is not None else f"for_each {region.name!r}"


def _check_nesting(prefix: str, region: Region, regions: tuple[Region, ...], by_name: Mapping[str, Node | Control]) -> None:
    what = _what(region)
    if not region.nodes:
        raise ValueError(f"{prefix}{what} has no nodes")
    if region.name in by_name:
        raise ValueError(f"{prefix}{what} has the name of a node: a loop's or for_each's name is a path segment of its rounds or items")
    for other in regions:
        if other is region:
            continue
        mine, theirs = region.nodes, other.nodes
        if not (mine <= theirs or theirs <= mine or mine.isdisjoint(theirs)):
            raise ValueError(f"{prefix}{what} and region {other.name!r} overlap: regions nest inside each other or stay apart")
        if mine == theirs and other.repeats:
            raise ValueError(f"{prefix}{what} and region {other.name!r} have the same nodes: nest one inside the other")
        if region.loop is not None and other.repeats and theirs < mine and region.loop.head in theirs:
            raise ValueError(f"{prefix}the head {region.loop.head!r} of {what} is inside region {other.name!r}, which is nested in it")


def _plain_key(prefix: str, keys: Mapping[str, Key], name: str, what: str, reducers: tuple[str, ...] = ("last",)) -> None:
    key = keys.get(name)
    if key is None:
        raise ValueError(f"{prefix}{what} names the key {name!r}, which the activity does not have")
    if key.reducer not in reducers:
        raise ValueError(f"{prefix}{what} names the key {name!r}, which has the {key.reducer} reducer: it needs a plain key")
    if key.read_only:
        raise ValueError(f"{prefix}{what} names the key {name!r}, an in parameter of the activity: in parameters are read-only")


def _check_keys(prefix: str, region: Region, keys: Mapping[str, Key]) -> None:
    what = _what(region)
    if region.loop is not None:
        if region.loop.round_key:
            _plain_key(prefix, keys, region.loop.round_key, f"{what}: round_key")
        return
    each = region.for_each
    if each is None:  # intentional: only loops and for_each regions are checked here
        return
    if each.items is None:
        raise ValueError(f"{prefix}{what} has no items")
    own = [name for name in (each.item_key, each.index_key, *each.locals) if name]
    if len(set(own)) != len(own):
        raise ValueError(f"{prefix}{what} names one of its own keys twice (item_key, index_key, locals)")
    for name in own:
        _plain_key(prefix, keys, name, f"{what}: its own key")
    for result in each.results:
        _plain_key(prefix, keys, result.key, f"{what}: a result", ("last", "append"))
        if result.param not in own:
            raise ValueError(
                f"{prefix}{what}: a result reads {result.param!r}, which is not one of its own keys ({', '.join(own) or 'none'})"
            )


def _ways(
    nodes: tuple[Node | Control, ...], regions: tuple[Region, ...], out: Mapping[str, list[str]], entries: tuple[str, ...]
) -> list[Way]:
    """Every way a flow reaches a node: edges, start nodes, steps' clauses and regions' own clauses."""
    ways: list[Way] = [
        (frozenset({source}), target, f"the edge {source!r} -> {target!r}") for source, targets in out.items() for target in targets
    ]
    ways += [(None, name, f"the start node {name!r}") for name in entries]
    for node in nodes:
        if isinstance(node, Node):
            ways += [(frozenset({node.name}), c.goto, f"a clause of {node.name!r}") for c in node.catch if c.goto != END]
    for region in regions:
        ways += [(region.nodes, c.goto, f"a clause of region {region.name!r}") for c in region.catch if c.goto != END]
    return ways


def _gate(prefix: str, region: Region, ways: list[Way], by_name: Mapping[str, Node | Control]) -> Gate:
    """A loop's or for_each's ways in (to its head, or to one first node) and out (edges to one node)."""
    what = _what(region)
    inside = region.nodes
    entering = [(target, text) for source, target, text in ways if target in inside and not (source is not None and source <= inside)]
    if region.loop is not None:
        head = region.loop.head
        node = by_name.get(head)
        if head not in inside or not isinstance(node, Control) or node.kind != "merge":
            raise ValueError(f"{prefix}the head {head!r} of {what} is not a merge inside it")
        for target, text in entering:
            if target != head:
                raise ValueError(f"{prefix}{text} goes into {what} at {target!r}: every way into a loop goes to its head {head!r}")
        entry: str | None = head
    else:
        targets = list(dict.fromkeys(target for target, _ in entering))
        if len(targets) > 1:
            raise ValueError(f"{prefix}{what} is entered at {targets[0]!r} and at {targets[1]!r}: every way into it goes to one node")
        entry = targets[0] if targets else None
    leaving = [
        (next(iter(source)), target)
        for source, target, text in ways
        if text.startswith("the edge") and source is not None and source <= inside and target not in inside
    ]
    exits = list(dict.fromkeys(target for _, target in leaving))
    if len(exits) > 1:
        raise ValueError(f"{prefix}{what} leaves to {exits[0]!r} and to {exits[1]!r}: every way out of it goes to one node")
    exit_ = exits[0] if exits else END
    after = by_name.get(exit_)
    if isinstance(after, Control) and after.kind == "join" and len(leaving) > 1:
        raise ValueError(f"{prefix}{what} leaves to the join {exit_!r} on {len(leaving)} edges: its flows leave it as one, on one edge")
    for clause in region.catch:
        if clause.goto in inside:
            raise ValueError(f"{prefix}a clause of {what} goes to {clause.goto!r}, inside it: its clauses are its ways out on a failure")
    if region.loop is not None and any(source == region.loop.head for source, _ in leaving):
        raise ValueError(f"{prefix}the head {region.loop.head!r} of {what} leads out of it: its edge goes into the loop's body")
    return Gate(entry, exit_, leaving[0][0] if leaving else None)
