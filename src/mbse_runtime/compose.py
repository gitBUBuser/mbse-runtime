# SPDX-License-Identifier: Apache-2.0
"""Composition: a step that calls another activity, a parallel map, and teams.

A call runs the other activity as a nested run and a map fans out one nested run per item (`contracts/calls.py`).
Generated code calls every public function here.

A call in generated code:

    async def sub_agent_session(state):
        update, final = await call(AGENT_LOOP, state, args={"message": state.get("subtask")}, max_depth=5, recursive=True)
        update["part"] = final.get("result")  # part = result
        return update

A team in generated code (the exporter writes the workers' wrappers and the aggregation):

    SESSIONS_SPAWN_TEAM = Team("sessions_spawn", "map", workers=[Node("sub_agent_session", wrapper, id=...)],
                               aggregate=sessions_spawn_aggregate, over="spawn", item_key="subtask")

    async def sessions_spawn(state):
        final = await run_team(SESSIONS_SPAWN_TEAM, state)
        return merge_updates(final.get("team_updates", []))

Step limits are per run: a called activity counts its own steps against its own `max_steps` (the call is one step of its
caller); a team counts each lead turn and each worker turn against `Team.max_steps`. A wait for a person resets nothing.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import time
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, scheduler
from mbse_runtime import keys as keys_mod
from mbse_runtime.context import NODE, RUN, NodeInfo, RunInfo
from mbse_runtime.errors import RecursionLimitError, StepLimitError
from mbse_runtime.graph import END, Activity, Node
from mbse_runtime.keys import Key
from mbse_runtime.llm import trace

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

FINISH = "FINISH"
DEPTH = "depth"
PROCESSES = ("map", "sequential", "hierarchical")
_SUPERVISOR, _AGGREGATE = "_supervisor", "_aggregate"

_ITEM = context.ITEM  # the map item whose worker runs (a field of the Frame)


# --- calls --------------------------------------------------------------------------------------------------------


async def call(
    activity: Activity | Callable[[], Activity],
    state: Mapping[str, Any],
    *,
    args: Mapping[str, Any] | None = None,
    max_depth: int = 0,
    recursive: bool = False,
    as_tool: bool = False,
    origins: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Runs `activity` as a call from the running step and returns (update, final).

    In: the shared keys of `state`, the callee's locals and parameters at their defaults, then `args`.
    update: what the call changed in the shared keys, an append key reduced to its new items.
    final: the callee's final state; the generated step writes its result bindings from it.
    activity: the description, or a function returning it (a call between modules that import each other).
    max_depth: the callee's max recursion depth, given only where the export manages the built-in `depth` (not when the
        callee declares that parameter itself). recursive: the call recurses, so it runs one level deeper and fails
        with RecursionLimitError past max_depth; otherwise the callee runs at depth 0.
    as_tool: an activity an agent calls as a tool (state = `run_state()`); its run is its own path, not a map item's: below
        the `call_tool` step that calls it ("<place>/call_tool"; an agent turn's inner step: "<its path>/call_tool").
    A callee that acts as one step (`Activity.acts_as_one_step`) opens a frame, not a nested run (`llm.trace.open_frame`):
    its steps report as inner steps of the acting step and send no `run_started` / `run_finished`. origins: where each
    of its `in` keys came from ("own" or "data": the call boundary's input to `handlers.llm_call.model_choice`).
    A failure leaves the callee with its own type and step and reaches the calling step's retry and clauses.
    It runs on the calling step's runtime.
    """
    rt = context.runtime()
    callee = activity if isinstance(activity, Activity) else activity()
    shared = [name for name, key in callee.keys.items() if key.shared]
    inputs = {name: state[name] for name in shared if name in state}
    for name, key in callee.keys.items():
        if not key.shared:
            inputs[name] = copy.deepcopy(key.default)  # every call starts with these
    inputs.update(args or {})
    if max_depth > 0:
        depth = int(state.get(DEPTH, 0)) + 1 if recursive else 0
        if depth > max_depth:
            raise RecursionLimitError(f"recursion limit of «activity» {callee.name} ({max_depth}) reached at depth {depth}")
        inputs[DEPTH] = depth

    parent, node = RUN.get(), NODE.get()
    step = node.name if node is not None else callee.name
    if parent is None:
        run = RunInfo(path=f"{callee.name}#1", activity=callee.name)  # outside a run: this call is the top-level run
    elif callee.acts_as_one_step and node is not None:
        # no run: the callee's steps are inner steps of the acting step
        run = trace.open_frame(callee.name, origins, inner=trace.inner_step_of(node) if as_tool else None)
    elif parent is _ITEM.get() and not as_tool:
        # the map's worker is this call: the item's path is the called run's
        run = RunInfo(parent.path, callee.name, parent.depth, parent.resources, parent.calls)
    else:
        # an inner step of a frame is no model node: the run carries the acting chain the frame already has
        here = (node.id,) if node is not None and node.id and parent.frame is None else ()
        inner = trace.inner_step_of(node) if as_tool else None  # an agent turn's tool call: its inner step is the base
        base = f"{inner.path}/{inner.node}" if inner is not None else f"{context.place_path()}/{step}"
        # a step inside a loop or for_each starts its call at its place: "Main#1/loop#2/<step>"
        run = RunInfo(base, callee.name, parent.depth + 1, parent.resources, parent.calls + here)
    try:
        final = await scheduler.execute(rt, callee, inputs, run=run)
    finally:
        if parent is None:
            await run.resources.aclose()
    append = {name for name in shared if callee.keys[name].reducer == "append"}
    before = {name: state.get(name, callee.keys[name].default) for name in shared}  # not passed = started at its default
    return subgraph_update(before, {name: final[name] for name in shared}, append), final


# --- parallel map -------------------------------------------------------------------------------------------------


def items_of(value: Any) -> list[Any]:
    """A map's items: the list itself; nothing for None or ""; any other value is the only item."""
    return value if isinstance(value, list) else ([] if value in (None, "") else [value])


def map_concurrency(rt: Runtime) -> int | None:
    """Setting limits.map_concurrency (MBSE_MAP_CONCURRENCY): how many map items run at once; None = all."""
    most = rt.settings.setting("limits.map_concurrency", env="MBSE_MAP_CONCURRENCY", model=None, parse=int)
    return int(most) if most and int(most) > 0 else None


async def map_items(
    rt: Runtime,
    state: Mapping[str, Any],
    items: Sequence[Any],
    workers: Sequence[Node],
    *,
    item_key: str,
    team: str,
    tool_run: bool = False,
) -> list[dict[str, Any]]:
    """One run per item and worker, all concurrent. Returns what each returned, ordered by item, then worker.

    A worker gets `{**state, item_key: item, "team_item": index}` and the run path
    "<path>/<team>[<index>]/<worker>" (<path> with the team step's place when it runs inside a loop or for_each). The
    first failure cancels the others and is raised.
    Setting limits.map_concurrency (MBSE_MAP_CONCURRENCY) caps how many run at once; by default all do.
    """
    most = map_concurrency(rt)
    gate = asyncio.Semaphore(most) if most else None
    parent, step = RUN.get(), NODE.get()
    here = (step.id,) if step is not None and step.id else ()
    base = context.place_path()

    async def one(index: int, item: Any, worker: Node) -> dict[str, Any]:
        given = {**copy.deepcopy(dict(state)), item_key: copy.deepcopy(item), "team_item": index}
        if parent is not None:
            path = f"{base}/{team}[{index}]/{worker.name}"
            run = RunInfo(path, parent.activity, parent.depth + 1, parent.resources, parent.calls + here)
            RUN.set(run)  # this coroutine is a task of its own: the context is its copy
            _ITEM.set(run)
            context.PLACE.set(None)  # the item's run path holds the team step's place
        if gate is None:
            return await _member(rt, worker, given, tool_run, team)
        async with gate:
            return await _member(rt, worker, given, tool_run, team)

    return await scheduler.gather_or_cancel([one(index, item, worker) for index, item in enumerate(items) for worker in workers])


class _NotRemembered(dict[str, Any]):
    """A team worker's `NodeInfo.extra` when its lead has no tool run: writes are dropped, so "allow always" is
    remembered neither in the turn nor in the Data Store."""

    def __setitem__(self, key: Any, value: Any) -> None:
        pass


async def _member(rt: Runtime, node: Node, state: Mapping[str, Any], tool_run: bool, team: str) -> dict[str, Any]:
    """One turn of a team's worker: no retry, clauses or tag of its own (the team step's apply). Its node events name
    the team step (`team`), under the run path of its map item, or of the team step's run.

    Its tool loop sees what it saw in the export: no run state and no memory; or, under a lead that has a tool run
    (`Team.tool_run`), the lead's state, id and memory."""
    lead = NODE.get() if tool_run else None
    if lead is not None:
        info = NodeInfo(node.name, node.label, lead.id, lead.state, lead.extra)
    else:
        info = NodeInfo(node.name, node.label, node.id or node.name, {}, _NotRemembered())
    token = NODE.set(info)
    run = RUN.get()
    current = scheduler.ACTIVITY.get()
    where = {"activity": current.name if current is not None else "", "node": node.id or node.name, "team": team}
    try:
        rt.events.emit("node_started", **where)
        started = time.perf_counter()
        await rt.hooks.call("on_node_start", run, info)
        try:
            result = await scheduler.call_fn(node.fn, copy.deepcopy(dict(state)))
            update = dict(result or {})
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            rt.events.emit("node_finished", **where, keys=[], error=str(error), duration=time.perf_counter() - started)
            await rt.hooks.call("on_node_end", run, info, None, error)
            raise
        rt.events.emit("node_finished", **where, keys=sorted(update), error=None, duration=time.perf_counter() - started)
        await rt.hooks.call("on_node_end", run, info, update, None)
        return update
    finally:
        NODE.reset(token)


# --- teams --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Team:
    """A supervisor's team (each is a graph of its own, run by `run_team`).

    name: the team step's node name (run paths of map items).
    process: "map" (every worker on every item, then the aggregation), "sequential" (each worker once, in team
        order) or "hierarchical" (the supervisor picks until FINISH).
    workers: in team order; `fn` is the worker's team wrapper, which returns team_results (and team_updates / team_pins).
    aggregate: the lead's own turn, `fn(team state) -> update` with team_updates.
    supervisor: `fn(team state) -> {"team_next": worker node | "FINISH"}`; required for hierarchical, built in for
        sequential.
    over / item_key: map - the list key, and the key that gets each item.
    pins: map - some worker has output pins, so the team state collects team_pins.
    tool_run: the lead's own step has tools and the export wrapped it with `_tool_run` (its workers' tool loops
        then share the lead's state and "allow always" memory).
    max_steps: the team's step limit, counting each lead turn and each worker turn (a map: each item x worker, and the
        aggregation). Defaults: map 10, sequential 2 x workers + 5; hierarchical must give it (2 x max rounds + 5).
        An activity worker's own steps count against that activity's limit.
    """

    name: str
    process: str
    workers: Sequence[Node]
    aggregate: Callable[..., Any]
    supervisor: Callable[..., Any] | None = None
    over: str = ""
    item_key: str = ""
    pins: bool = False
    tool_run: bool = False
    max_steps: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "workers", tuple(self.workers))
        if self.process not in PROCESSES:
            raise ValueError(f"team {self.name}: process {self.process!r} is none of {', '.join(PROCESSES)}")
        if self.process == "hierarchical" and (self.supervisor is None or self.max_steps is None):
            raise ValueError(f"team {self.name}: a hierarchical team needs its supervisor and max_steps")
        if self.process == "map" and not (self.over and self.item_key):
            raise ValueError(f"team {self.name}: a map needs over and item_key")
        if self.max_steps is None:
            object.__setattr__(self, "max_steps", 10 if self.process == "map" else 2 * len(self.workers) + 5)


class _TeamRun:
    """Mutable state and step-limit accounting for one `run_team` execution."""

    def __init__(self, rt: Runtime, team: Team, table: dict[str, Key], values: dict[str, Any], max_steps: int) -> None:
        self._rt = rt
        self._team = team
        self._table = table
        self.values = values
        self._max_steps = max_steps
        self._spent = 0
        step = NODE.get()  # the team step (its lead)
        self._here = (step.id,) if step is not None and step.id else ()

    def _count(self, turns: int) -> None:
        self._spent += turns
        if self._spent > self._max_steps:
            raise StepLimitError(
                f"team {self._team.name} reached its step limit ({self._max_steps} steps). Raise the team's max steps, or check its rounds."
            )

    async def _superstep(self, work: Coroutine[Any, Any, list[tuple[str, dict[str, Any]]]], turns: int = 1) -> None:
        try:
            self._count(turns)
        except StepLimitError:
            work.close()  # never started
            raise
        for _who, update in await work:  # the turns are sequential: each one's writes through the reducers, in order
            for name, value in update.items():
                if name in self._table:
                    self.values[name] = keys_mod.apply_write(self._table.get(name), self.values.get(name), value)

    async def _worker_turn(self, node: Node) -> list[tuple[str, dict[str, Any]]]:
        # a worker's turn runs in the team step's run, on the way through the team step: a question asked inside it
        # names the lead too (as a map's worker's does), so the lead's answer box offers it
        parent = RUN.get()
        token = RUN.set(dataclasses.replace(parent, calls=parent.calls + self._here)) if parent is not None and self._here else None
        try:
            return [(node.label, await _member(self._rt, node, dict(self.values), self._team.tool_run, self._team.name))]
        finally:
            if token is not None:
                RUN.reset(token)

    async def _lead_turn(self, fn: Callable[..., Any]) -> list[tuple[str, dict[str, Any]]]:
        return [(self._team.name, dict(await scheduler.call_fn(fn, dict(self.values)) or {}))]

    async def _fan_out(self, items: list[Any]) -> list[tuple[str, dict[str, Any]]]:
        updates = await map_items(
            self._rt,
            dict(self.values),
            items,
            self._team.workers,
            item_key=self._team.item_key,
            team=self._team.name,
            tool_run=self._team.tool_run,
        )
        return list(zip([worker.label for _ in items for worker in self._team.workers], updates, strict=True))

    async def run(self) -> dict[str, Any]:
        if self._team.process == "map":
            return await self._run_map()
        return await self._run_supervised()

    async def _run_map(self) -> dict[str, Any]:
        items = items_of(self.values.get(self._team.over))
        if items and self._team.workers:
            await self._superstep(self._fan_out(items), len(items) * len(self._team.workers))
        await self._superstep(self._lead_turn(self._team.aggregate))
        return self.values

    async def _run_supervised(self) -> dict[str, Any]:
        members = {worker.name: worker for worker in self._team.workers}
        supervisor = self._team.supervisor or (lambda seen: {"team_next": next_in_order(seen, members)})
        current_step = _SUPERVISOR
        while current_step != END:
            if current_step == _SUPERVISOR:
                await self._superstep(self._lead_turn(supervisor))
                chosen = self.values["team_next"]
                if chosen != FINISH and chosen not in members:
                    raise ValueError(f"team {self._team.name}: the supervisor chose {chosen!r}, which is not one of its workers")
                current_step = _AGGREGATE if chosen == FINISH else chosen
            elif current_step == _AGGREGATE:
                await self._superstep(self._lead_turn(self._team.aggregate))
                current_step = END
            else:
                await self._superstep(self._worker_turn(members[current_step]))
                current_step = _SUPERVISOR
        return self.values


async def run_team(team: Team, state: Mapping[str, Any], *, keys: Mapping[str, Key] | None = None) -> dict[str, Any]:
    """Runs a team from the team step's state and returns the team's final state (`team_updates` is what the step
    hands back through `merge_updates`). keys: the reducers of the step's activity (default: the running one's).
    It runs on the calling step's runtime."""
    rt = context.runtime()
    if keys is None:
        current = scheduler.ACTIVITY.get()
        if current is None:
            raise RuntimeError(f"team {team.name} runs outside an activity: pass its keys")
        keys = current.keys
    table = _team_keys(keys, team.pins)
    values = _team_input(table, state)
    if team.max_steps is None:
        raise ValueError(f"team {team.name}: max_steps is not set")
    return await _TeamRun(rt, team, table, values, team.max_steps).run()


def _team_keys(keys: Mapping[str, Key], pins: bool) -> dict[str, Key]:
    own = [
        Key("team_results", [], reducer="append", shared=False),
        Key("team_updates", [], reducer="append", shared=False),
        Key("team_next", shared=False),
        Key("team_item", shared=False),
    ]
    if pins:
        own.append(Key("team_pins", [], reducer="append", shared=False))
    return {**keys, **keys_mod.table(own)}


def _team_input(table: Mapping[str, Key], state: Mapping[str, Any]) -> dict[str, Any]:
    """The team graph's input: reducers start empty, and a plain key nobody has written yet is absent (team_next)."""
    values: dict[str, Any] = {}
    for name, key in table.items():
        empty: Any = [] if key.reducer == "append" else ({} if key.reducer == "merge" else None)
        if name in state:
            values[name] = keys_mod.apply_write(key, empty, state[name])
        elif empty is not None:
            values[name] = empty
    return values


# --- the helpers of generated team and call code ------------------------------------------------------------------


def _keys_with(reducer: str) -> set[str]:
    current = scheduler.ACTIVITY.get()
    return {name for name, key in current.keys.items() if key.reducer == reducer} if current is not None else set()


def subgraph_update(before: Mapping[str, Any], after: Mapping[str, Any], append: Collection[str] | None = None) -> dict[str, Any]:
    """What a nested run changed: append keys reduced to their new items, so nothing is applied twice."""
    append = _keys_with("append") if append is None else append
    update: dict[str, Any] = {}
    for key, value in after.items():
        old = before.get(key)
        if value == old:
            continue
        if key in append and isinstance(value, list) and isinstance(old, list) and value[: len(old)] == old:
            tail = value[len(old) :]
            if tail:
                update[key] = tail
        else:
            update[key] = value
    return update


def merge_updates(
    updates: Sequence[Mapping[str, Any]], append: Collection[str] | None = None, merge: Collection[str] | None = None
) -> dict[str, Any]:
    """What a team changed, as one update for the activity: appends concatenated, merges merged, last write wins."""
    append = _keys_with("append") if append is None else append
    merge = _keys_with("merge") if merge is None else merge
    merged: dict[str, Any] = {}
    for update in updates:
        for key, value in update.items():
            if key in append and key in merged:
                merged[key] = merged[key] + value
            elif key in merge and key in merged:
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def collect_pins(
    updates: Sequence[Mapping[str, Any]], append: Collection[str] | None = None, merge: Collection[str] | None = None
) -> dict[str, Any]:
    """A map's worker pins, collected per item: one list per pin, or what the key's reducer does with them."""
    append = _keys_with("append") if append is None else append
    merge = _keys_with("merge") if merge is None else merge
    collected: dict[str, Any] = {}
    for update in updates:
        for key, value in update.items():
            if key in append:
                collected[key] = collected.get(key, []) + value
            elif key in merge:
                collected[key] = {**collected.get(key, {}), **value}
            else:
                collected.setdefault(key, []).append(value)
    return collected


def next_in_order(state: Mapping[str, Any], workers: Collection[str], max_rounds: int | None = None) -> str:
    """A sequential lead's choice, and a hierarchical one's offline: each worker once, in team order, then FINISH."""
    done = [result["node"] for result in state.get("team_results", [])]
    if max_rounds is not None and len(done) >= max_rounds:
        return FINISH
    return next((node for node in workers if node not in done), FINISH)


def pick_worker(reply: str, workers: Mapping[str, str]) -> str:
    """The worker a supervisor's reply names first (its node name), or FINISH. workers: node name -> name."""
    text = reply.lower()
    found = [(text.find(name.lower()), node) for node, name in workers.items() if name.lower() in text]
    if "finish" in text:
        found.append((text.find("finish"), FINISH))
    return min(found)[1] if found else FINISH


def team_lines(results: Sequence[Mapping[str, Any]]) -> str:
    """The team's results as the lead's prompt lists them."""
    return "\n".join(f"- {result['worker']}: {result['output']}" for result in results) or "(none)"
