# SPDX-License-Identifier: Apache-2.0
"""The token-flow scheduler: runs an `Activity` description by moving tokens along its edges.

A run starts one token per entry. A token sits at a node and carries its own state (the branch state), its lineage (which
forks it came out of, and which branch of each) and its history (the ids of every write its state contains). Steps run
as tasks as soon as a token reaches them; one slow step never holds another branch back (`_Run._loop`). Control nodes
(fork, join, merge, finals) are passed synchronously when a token reaches them.

The rules (the spec is the contract suite, `contracts/`):
- A fork replaces its token by one per outgoing edge, each with a deep copy of the state. A merge passes every token on.
  A join keeps one queue per incoming edge and fires when each has a token that came out of one fork: it continues as one
  token whose state is the replay of the branches' writes. A flow final ends its token; an activity final ends the run,
  cancels the other tokens and keeps only what the reaching token and the tokens that ended before wrote.
- Every write a step makes is a record `(id, lineage, key, value, step)`. The state of a joined token, and the end state
  of a run, are `replay(input, records)`: the records applied through the keys' reducers in the scope-tree order (writes
  before a fork, then branch 0, then branch 1 ..., then the writes after the join), never in timing order, so a run is
  repeatable. Two records in parallel branches on a "last" key raise ParallelWriteError, whatever their values.
- A step's task: the step limit (`activity.max_steps`, counted per run, a retry does not count), the debug gate,
  `node_started`, the attempts (retries as `Retry` says), then the update is applied to the token, then the route (a
  failing route is a failure of category `routing`, never retried). A failure after the last attempt goes to the first
  clause that catches it: the error dict is written, a region clause cancels every other flow in its region, and the
  token continues at the clause's goto. No clause: the run fails and every other task is cancelled.
- A run ends when no step runs and no token can move. Tokens left in join queues (a join that never fired) count as
  ended, with a warning in the log.
- Events (protocol/PROTOCOL.md), each with the run's path, nested runs (calls) included: `node_started`,
  `node_finished` (keys written, error, duration, and `next`: the nodes the token goes on to, by node id, "__end__" for
  its end), `state` (the keys written, with their new values: after the input of a top-level run, after each step that
  wrote something and after a join), `flow` (a token passes a control node). A nested run also emits `run_started`
  (its input) and `run_finished` (its end state, or its error; `cancelled` after an activity final); a top-level run's
  are its runner's. A retry emits `step_retrying`, a clause that catches `error_caught` (and `region_cancelled`).
- Breakpoints and stepping are the runtime's debug controller (`debug`): while it may hold a step, every step passes
  its gate right before it starts, and `node_started` goes out once it passed.
- Loop and for_each regions are `loops.Regions`: a token that crosses one of their edges is handed to it (`_arrive`),
  and it moves tokens with the helpers here. A token inside them carries its place (its rounds and items): the events
  of its steps and control nodes name it (`path`, `round`, `rounds`, `item`), joins inside a region join only tokens of
  the same place, and its writes are records like any. Activities without them take none of these paths.

The runner calls `run_activity` and `compose` reuses the helpers below; keep their signatures.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from mbse_runtime import context, failures, loops, pipeline, stepio
from mbse_runtime import keys as keys_mod
from mbse_runtime.context import PLACE, RUN, NodeInfo, Place, RunInfo
from mbse_runtime.errors import ParallelWriteError, ReadOnlyKeyError
from mbse_runtime.graph import END, Activity, Catch, Control, Node
from mbse_runtime.keys import Key
from mbse_runtime.llm import trace

if TYPE_CHECKING:
    from mbse_runtime.runtime import Runtime

log = logging.getLogger("mbse_runtime.scheduler")

FRAME_SILENT = ("run_started", "run_finished", "flow")  # what a frame never sends (its steps are inner steps)

ACTIVITY: context.FrameField[Activity | None] = context.FrameField("activity")
"""The activity whose run is current (its key table: the reducers a team or call helper writes through)."""


async def run_activity(
    rt: Runtime,
    activity: Activity,
    state: Mapping[str, Any],
    *,
    entry: Sequence[str] | None = None,
    path: str | None = None,
    info: RunInfo | None = None,
    skip_initial: Collection[str] = (),
) -> dict[str, Any]:
    """Runs one run of `activity` on the runtime `rt` and returns its final state (every key of the activity).

    state: the run's starting values, applied through the reducers; keys of the activity that are missing take their
        defaults, keys it does not have are ignored.
    entry: the start nodes (a trigger's own targets); None = `activity.entries`.
    path: the run path of a top-level run (default "<activity>#1"). A call with a path, or without a current run, is a
        top-level run: it sets a new `RunInfo` with fresh `RunResources` and closes them when it ends, failed runs
        included. Without a path inside a run it is a nested run of the current one ("<path>/<activity>", sharing its
        resources, its events under its own path); `compose.call` / `compose.run_team` are the usual way to start those.
        Every run counts its own steps against its own activity's `max_steps`.
    info: the `RunInfo` of a top-level run, when the caller wants to read what the run leaves on it (`cancelled`).
    """
    parent = RUN.get()
    if parent is None or path is not None:
        run = info or RunInfo(path=path or f"{activity.name}#1", activity=activity.name)
        try:
            return await execute(rt, activity, state, run=run, entry=entry, top=True, skip_initial=skip_initial)
        finally:
            await run.resources.aclose()
    run = RunInfo(
        path=f"{parent.path}/{activity.name}",
        activity=activity.name,
        depth=parent.depth + 1,
        resources=parent.resources,
        calls=parent.calls,
    )
    return await execute(rt, activity, state, run=run, entry=entry, skip_initial=skip_initial)


async def execute(
    rt: Runtime,
    activity: Activity,
    state: Mapping[str, Any],
    *,
    run: RunInfo,
    entry: Sequence[str] | None = None,
    top: bool = False,
    skip_initial: Collection[str] = (),
) -> dict[str, Any]:
    """Runs `activity` as the run `run` (set as `RUN` while it runs; its resources are not closed here). The run starts
    at no place: a call from a step inside a region carries that step's place in its run path instead."""
    tokens = (RUN.set(run), ACTIVITY.set(activity), PLACE.set(None))
    try:
        return await _Run(rt, activity, run, top, skip_initial=frozenset(skip_initial)).go(state, entry)
    finally:
        PLACE.reset(tokens[2])
        ACTIVITY.reset(tokens[1])
        RUN.reset(tokens[0])


# --- helpers shared with `compose` -------------------------------------------------------------------------------


def input_state(keys: Mapping[str, Key], state: Mapping[str, Any]) -> dict[str, Any]:
    """A run's starting state: each given value through its key's reducer (an append key starts empty, a merge key
    at {}), every other key of the table at a fresh copy of its default; keys outside the table are dropped."""
    values: dict[str, Any] = {}
    for name, key in keys.items():
        if name not in state:
            values[name] = copy.deepcopy(key.default)
        elif key.reducer == "append":
            values[name] = keys_mod.apply_write(key, [], state[name])
        elif key.reducer == "merge":
            values[name] = keys_mod.apply_write(key, {}, state[name])
        else:
            values[name] = state[name]
    return values


is_async = context.is_async
call_fn = context.call_fn


def node_info(node: Node, state: Mapping[str, Any]) -> NodeInfo:
    rt = context.CURRENT.get()
    return NodeInfo(
        name=node.name,
        title=node.label,
        id=node.id or node.name,
        state=MappingProxyType(dict(state)),
        io=stepio.start() if rt is not None and rt.events.observed else None,  # recorded only while someone listens
    )


def normalize_update(node: Node, result: Any, keys: Mapping[str, Key], extra: Mapping[str, Any]) -> dict[str, Any]:
    """A node's return value as an update: None = nothing; keys outside the table dropped; helper updates merged."""
    if result is None:
        result = {}
    if not isinstance(result, Mapping):
        raise TypeError(f"step {node.label!r} returned {type(result).__name__}, expected a dict of keys to update (or None)")
    update = {name: value for name, value in result.items() if name in keys}
    update.update({name: value for name, value in extra.items() if name in keys})
    return update


async def gather_or_cancel(coros: Iterable[Awaitable[Any]]) -> list[Any]:
    """Runs coroutines concurrently and returns their results in order. The first failure cancels the others, waits
    until they have stopped, and is raised (as for a superstep's tasks)."""
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    try:
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            ended = [task for task in tasks if task in done]
            failed = [error for task in ended if not task.cancelled() and (error := task.exception()) is not None]
            if failed:  # a stop (BudgetExceeded) wins over a failure, which a caller's clause could catch
                raise next((error for error in failed if not isinstance(error, Exception)), failed[0])
            if any(task.cancelled() for task in ended):
                raise asyncio.CancelledError()
        return [task.result() for task in tasks]
    finally:
        unfinished = [task for task in tasks if not task.done()]
        for task in unfinished:
            task.cancel()
        if unfinished:
            await asyncio.gather(*unfinished, return_exceptions=True)


# --- one run ------------------------------------------------------------------------------------------------------

Lineage = tuple[tuple[int, frozenset[int]], ...]
OrderKey = tuple[tuple[tuple[int, int, int], ...], int]
_DONE: frozenset[int] = frozenset()


class _History:
    """Append-only record-id chain shared across forks without copying and flattened on joins."""

    __slots__ = ("items", "parent")

    def __init__(self, items: list[int] | None = None, parent: _History | None = None) -> None:
        self.parent = parent
        self.items: list[int] = [] if items is None else items

    def append(self, record: int) -> None:
        self.items.append(record)

    def fork(self) -> _History:
        return _History(parent=self if self.items else self.parent)

    def collect(self, into: set[int], seen: set[int]) -> None:
        chunk: _History | None = self
        while chunk is not None:
            chunk_id = id(chunk)
            if chunk_id in seen:
                break
            seen.add(chunk_id)
            into.update(chunk.items)
            chunk = chunk.parent


class _Record:
    """One committed write with its precomputed scope-tree sort key and open fork frames."""

    __slots__ = ("id", "key", "label", "open_frames", "order_key", "value")

    def __init__(self, record_id: int, lineage: Lineage, key: str, value: Any, label: str) -> None:
        self.id = record_id
        self.key = key
        self.value = value
        self.label = label
        self.order_key: OrderKey = (
            tuple((frame, sys.maxsize, 0) if branches is _DONE else (frame, max(branches), len(branches)) for frame, branches in lineage),
            record_id,
        )
        self.open_frames: Lineage = tuple((frame, branches) for frame, branches in lineage if branches is not _DONE)


@dataclass(eq=False)
class _Token:
    """A flow of control: where it is, its own state, which forks it came out of, every write its state holds and its
    place: the rounds and items of the loop and for_each regions it is in (`loops`), outermost first."""

    node: str
    state: dict[str, Any]
    lineage: Lineage = ()
    history: _History = field(default_factory=_History)
    place: tuple[Any, ...] = ()


@dataclass
class _Outcome:
    """What a step's task hands the loop: its token has been written to; the loop moves it on."""

    token: _Token
    node: Node
    targets: list[str]
    region: str | None = None
    caught: bool = False  # a clause caught its failure: the targets are the clause's handler


class _Run:
    def __init__(self, rt: Runtime, activity: Activity, run: RunInfo, top: bool, *, skip_initial: frozenset[str] = frozenset()) -> None:
        self.rt = rt
        self.events = rt.events
        self.hooks = rt.hooks
        self.activity = activity
        self.keys = activity.keys
        self.run = run
        self.top = top
        self.skip_initial = skip_initial
        self.input: dict[str, Any] = {}
        self.records: list[_Record] = []
        self.frames = 0  # fork firings so far (frame 0 is the entries' virtual fork)
        self.frame_sizes: dict[int, int] = {}  # frame -> total branch count, so completed forks collapse on join
        self.steps = 0  # steps started: the step limit counts these
        self.running: dict[asyncio.Future[_Outcome], _Token] = {}
        # (join, place) -> incoming source -> its flows, first in first out (a join inside a region: per round or item)
        self.queues: dict[tuple[str, tuple[Any, ...]], dict[str, deque[_Token]]] = {}
        self.ended: list[_Token] = []
        self.final: _Token | None = None  # the token that reached an activity final
        self.cancelled: list[str] = []  # the node ids an activity final dropped
        self.regions = loops.Regions(self)
        # the routers of a frame report nothing (ids)
        self.decisions = {n.id or n.name for n in activity.nodes if isinstance(n, Node) and n.decision} if run.frame is not None else set()

    # events -----------------------------------------------------------------------------------------------------

    def _emit(self, kind: str, /, *, at: Place | None = None, **data: Any) -> None:
        """An event of this run. `at`: the place it happened at (a token's); default: the running step's (`PLACE`).
        A frame (`RunInfo.frame`) is not a run: its steps report as inner steps of the acting step (`_emit_inner`)."""
        place = at if at is not None else PLACE.get()
        if self.run.frame is not None:
            self._emit_inner(kind, place, data)
            return
        if place is not None:
            data |= place.fields(self.run.path)
        self.events.emit(kind, run_path=self.run.path, activity=self.activity.name, **data)

    def _emit_inner(self, kind: str, place: Place | None, data: dict[str, Any]) -> None:
        """An event of a step of a frame: the shape of an inner step (`llm.trace.inner_where`: the place, the frame's
        activity, the step, the frame it acts in). No `run_*` or `flow`, no `next` on a finished step, and a router
        reports no step events."""
        frame = self.run.frame
        node = data.pop("node", None)
        if frame is None or kind in FRAME_SILENT or (kind in ("node_started", "node_finished") and node in self.decisions):
            return
        data.pop("next", None)
        if place is None:
            where = trace.inner_where(frame.fields(), self.activity.name, node, self.run.path)
        else:
            where = trace.inner_where(
                frame.fields(),
                self.activity.name,
                node,
                place.path(self.run.path),
                round_no=place.round,
                rounds=place.rounds,
                item=place.item,
            )
        self.events.emit(kind, **where, **data)

    def _frame_tag(self) -> dict[str, Any]:
        """`{"frame": ...}` on an event a frame's run sends (a `log`), else nothing."""
        frame = self.run.frame
        return {"frame": frame.fields()} if frame is not None else {}

    def _emit_state(self, values: Mapping[str, Any], written: Iterable[str], *, at: Place | None = None) -> None:
        self._emit("state", at=at, values={name: values[name] for name in sorted(written) if name in values})

    def _emit_place_entry(self, state: dict[str, Any], written: Collection[str], *, at: Place | None = None) -> None:
        if self.run.frame is not None:
            self._emit("state", at=at, values=dict(state), snapshot=True)
        elif written:
            self._emit_state(state, written, at=at)

    def _id(self, name: str) -> str:
        if name == END:
            return END
        node = self.activity.by_name.get(name)
        return (node.id or name) if node is not None else name

    # one run ----------------------------------------------------------------------------------------------------

    async def go(self, state: Mapping[str, Any], entry: Sequence[str] | None) -> dict[str, Any]:
        stepio.forget_environment()  # a run reads the environment's credential values afresh
        values = keys_mod.start(
            self.keys,
            input_state(self.keys, state),
            order=self.activity.init_order,
            skip=self.skip_initial,
        )  # initial values: no event of their own
        self.input = copy.deepcopy(values)
        if self.top:
            given = [name for name in state if name in self.keys]
            if given:
                self._emit_state(values, given)
            return await self._flow(entry)
        if self.run.frame is not None:
            self._emit_place_entry(values, ())
            self.rt.debug.began(self.run.path)
            try:
                return await self._flow(entry)
            finally:
                self.rt.debug.ended(self.run.path)
        self._emit("run_started", calls=list(self.run.calls), state=values)
        self.rt.debug.began(self.run.path)
        try:
            final = await self._flow(entry)
        except asyncio.CancelledError:
            self._emit("run_finished", state=values, error="cancelled")
            raise
        except BaseException as error:
            self._emit("run_finished", state=values, error=str(error))
            raise
        finally:
            self.rt.debug.ended(self.run.path)
        extra: dict[str, Any] = {"cancelled": self.cancelled} if self.final is not None else {}
        self._emit("run_finished", state=final, error=None, **extra)
        return final

    async def _flow(self, entry: Sequence[str] | None) -> dict[str, Any]:
        activity = self.activity
        start = tuple(dict.fromkeys(activity.entries if entry is None else entry))
        for name in start:
            if name not in activity.by_name:
                raise ValueError(f"«activity» {activity.name} has no node {name!r} to start at")
        try:
            if len(start) > 1:
                self.frame_sizes[0] = len(start)
            for index, name in enumerate(start):
                lineage: Lineage = ((0, frozenset({index})),) if len(start) > 1 else ()
                self._arrive(_Token(name, copy.deepcopy(self.input), lineage), name)
            if self.regions.active:
                await self.regions.settle()
            await self._loop()
            return self._finish()
        finally:
            await self._stop_tasks(list(self.running))

    async def _loop(self) -> None:
        """Waits for the first step task to finish and moves its token on, until nothing runs or an activity final."""
        while self.running and self.final is None:
            done, _ = await asyncio.wait(list(self.running), return_when=asyncio.FIRST_COMPLETED)
            finished = [task for task in self.running if task in done]
            failed = [error for task in finished if not task.cancelled() and (error := task.exception()) is not None]
            if failed:  # a stop (BudgetExceeded) wins over a failure, which a caller's clause could catch
                raise next((error for error in failed if not isinstance(error, Exception)), failed[0])
            if any(task.cancelled() for task in finished):
                raise asyncio.CancelledError()
            for task in finished:
                if task not in self.running:  # a region cancelled it meanwhile
                    continue
                del self.running[task]
                outcome = task.result()
                node = self._id(outcome.node.name)
                if outcome.caught and outcome.token.place:  # its handler may lie outside the loops or for_each it ran in
                    await self.regions.escape(outcome.token, node, outcome.targets[0])
                if outcome.region is not None:
                    await self._cancel_region(outcome.region, outcome.token, node)
                self._move(outcome.token, outcome.node.name, outcome.targets)
                if self.regions.active:
                    await self.regions.settle()
                if self.final is not None:
                    break

    async def _stop_tasks(self, tasks: list[asyncio.Future[_Outcome]]) -> None:
        for task in tasks:
            self.running.pop(task, None)
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _cancel_region(self, name: str, catching: _Token, node: str) -> None:
        """A try region's clause caught a failure (of step `node`, or of a loop or for_each): every other flow in the
        region stops, in the catching flow's rounds and items when the region lies inside loops or for_each regions."""
        region = next(r for r in self.activity.regions if r.name == name)
        same = self.regions.same_pass(region, catching)
        dropped: set[str] = set()
        stopped = []
        for task, token in list(self.running.items()):
            if token is not catching and token.node in region.nodes and same(token.place):
                dropped.add(self._id(token.node))
                stopped.append(task)
        await self._stop_tasks(stopped)
        for (join, place), queues in self.queues.items():
            if join in region.nodes and same(place):
                for queue in queues.values():
                    if queue:
                        dropped.add(self._id(join))
                    queue.clear()
        if self.regions.active:
            dropped |= await self.regions.cancel_inside(region, catching)
        self._emit("region_cancelled", at=loops.where(catching.place), node=node, region=region.name, cancelled=sorted(dropped))

    # moving tokens ----------------------------------------------------------------------------------------------

    def _move(self, token: _Token, source: str, targets: Sequence[str]) -> None:
        self._arrive(token, targets[0] if targets else END, source)

    def _arrive(self, token: _Token, name: str, source: str | None = None) -> None:
        """The token reaches node `name` (from `source`): a step starts its task; a control node is passed at once. A
        move across a loop's or for_each's edge is the region's (`loops.Regions.crossing`)."""
        if self.final is not None:
            return  # the run is over: nothing else starts
        if self.regions.active and self.regions.crossing(token, name, source):
            return
        self._place(token, name, source)

    def _place(self, token: _Token, name: str, source: str | None = None) -> None:
        """The token is at node `name`, inside the regions its place names (the regions put it at a loop's head)."""
        if self.final is not None:
            return  # the run is over: nothing else starts
        if name == END:
            self._end(token)
            return
        node = self.activity.by_name[name]
        token.node = name
        if isinstance(node, Node):
            task = asyncio.ensure_future(self._task(token, node))
            self.running[task] = token
            return
        out = self.activity.out.get(name, ())
        at = loops.where(token.place)
        if node.kind == "fork":
            self._flow_event(node, out, at)
            self.frames += 1
            frame = self.frames
            self.frame_sizes[frame] = len(out)
            for index, target in enumerate(out):
                lineage = (*token.lineage, (frame, frozenset({index})))
                branch = _Token(target, copy.deepcopy(token.state), lineage, token.history.fork(), token.place)
                self._arrive(branch, target, name)
        elif node.kind == "merge":
            self._flow_event(node, out, at)
            self._arrive(token, out[0], name)
        elif node.kind == "join":
            self._join(token, node, source)
        elif node.kind == "flow_final":
            self._flow_event(node, (), at)
            self._end(token)
        else:  # activity_final
            self._flow_event(node, (), at)
            self.final = token

    def _end(self, token: _Token) -> None:
        """A flow ends (a flow final, or no way on): its writes count at the end of the run, or of its round or item."""
        if token.place:
            self.regions.ended(token)
        else:
            self.ended.append(token)

    def _flow_event(self, node: Control, targets: Iterable[str], at: Place | None = None) -> None:
        self._emit("flow", at=at, node=node.id or node.name, kind=node.kind, next=[self._id(target) for target in targets])

    def _join(self, token: _Token, node: Control, source: str | None) -> None:
        sources = tuple(dict.fromkeys(self.activity.incoming.get(node.name, ())))
        queues = self.queues.setdefault((node.name, token.place), {name: deque() for name in sources})
        queues[source if source in queues else sources[0]].append(token)
        target = self.activity.out[node.name][0]
        at = loops.where(token.place)
        while all(queues.values()):
            heads = [queue[0] for queue in queues.values()]
            if len(heads) == 1 and not self._has_open_frame(heads[0].lineage):  # nothing open was forked: pass it on
                queues[sources[0]].popleft()
                self._flow_event(node, [target], at)
                self._arrive(heads[0], target, node.name)
                continue
            shared = self._shared_frame(heads)
            if shared is None:
                return  # these flows did not come out of one fork: the join does not fire
            for queue in queues.values():
                queue.popleft()
            frame, branches = shared
            first = heads[0]
            cut = next(index for index, (number, _) in enumerate(first.lineage) if number == frame)
            ordered = self._ordered_history(heads)
            self._check_ordered(ordered)
            joined_lineage = self._joined_lineage(first.lineage[:cut], frame, branches)
            joined = _Token(target, self._replay_ordered(ordered), joined_lineage, _History(ordered), first.place)
            changed = [name for name in self.keys if joined.state.get(name) != first.state.get(name)]
            self._flow_event(node, [target], at)
            if changed:
                self._emit_state(joined.state, changed, at=at)
            self._arrive(joined, target, node.name)
            if self.final is not None:
                return

    @staticmethod
    def _has_open_frame(lineage: Lineage) -> bool:
        return any(branches is not _DONE for _, branches in lineage)

    def _joined_lineage(self, prefix: Lineage, frame: int, branches: frozenset[int]) -> Lineage:
        """Collapses a completed fork frame into a single marker so fork-join loops stay O(nesting depth)."""
        if len(branches) == self.frame_sizes.get(frame):
            return self._closed(prefix, frame)
        return (*prefix, (frame, branches))

    @staticmethod
    def _closed(prefix: Lineage, frame: int) -> Lineage:
        """`prefix` with the fork `frame` closed after it: a closed marker, which sorts after every write of its branches
        (it takes the place of a closed marker that ends `prefix`, so lineages stay O(nesting depth))."""
        if prefix and prefix[-1][1] is _DONE:
            return (*prefix[:-1], (frame, _DONE))
        return (*prefix, (frame, _DONE))

    @staticmethod
    def _shared_frame(heads: Sequence[_Token]) -> tuple[int, frozenset[int]] | None:
        """The open frame (searching from the innermost) that every head's lineage has with pairwise disjoint branches,
        and the union of its branches."""
        maps = [{frame: branches for frame, branches in head.lineage if branches is not _DONE} for head in heads]
        for frame, branches in reversed(heads[0].lineage):
            if branches is _DONE or not all(frame in found for found in maps):
                continue
            sets = [found[frame] for found in maps]
            total = frozenset().union(*sets)
            if len(total) == sum(len(part) for part in sets):
                return frame, total
        return None

    # records ----------------------------------------------------------------------------------------------------

    def _write(self, token: _Token, label: str, update: Mapping[str, Any], goto: str | None = None) -> None:
        """Applies a step's update to its token's state as records. The one place a step's writes (its result, a caught
        error's key) reach the state, so the one place that refuses a write to a read-only key (an `in` parameter).
        `goto`: a caught error's handler (where the flow goes next; see `loops.Regions.check_write`)."""
        for name in update:
            key = self.keys.get(name)
            if key is not None and key.read_only:
                raise ReadOnlyKeyError(
                    f"step {label!r} wrote {name!r}, an in parameter of the activity: in parameters are read-only. "
                    "Assign it to a new local and write that."
                )
        if token.place:
            self.regions.check_write(token, label, update, goto)
        for name, value in update.items():
            record_id = len(self.records)
            self.records.append(_Record(record_id, token.lineage, name, value, label))
            token.state[name] = keys_mod.apply_write(self.keys.get(name), token.state.get(name), value)
            token.history.append(record_id)

    def _order_key(self, record: int) -> OrderKey:
        """Where a record sorts: its precomputed place in the scope tree, never when it was made."""
        return self.records[record].order_key

    def _ordered_history(self, tokens: Iterable[_Token]) -> list[int]:
        ids: set[int] = set()
        seen: set[int] = set()
        for token in tokens:
            token.history.collect(ids, seen)
        return sorted(ids, key=self._order_key)

    def _replay_ordered(self, ordered: Sequence[int]) -> dict[str, Any]:
        state = copy.deepcopy(self.input)
        records = self.records
        keys = self.keys
        for record_id in ordered:
            record = records[record_id]
            state[record.key] = keys_mod.apply_write(keys.get(record.key), state.get(record.key), record.value)
        return state

    def _check_ordered(self, ordered: Sequence[int]) -> None:
        """Raises ParallelWriteError for the first two records of one "last" key that were written in parallel branches."""
        records = self.records
        keys = self.keys
        by_key: dict[str, list[tuple[int, int, Lineage]]] = {}
        seen_lineage: dict[str, set[Lineage]] = {}
        for pos, record_id in enumerate(ordered):
            record = records[record_id]
            open_frames = record.open_frames
            if not open_frames:
                continue
            name = record.key
            key = keys.get(name)
            if key is not None and key.reducer != "last":
                continue
            lineages = seen_lineage.setdefault(name, set())
            if open_frames in lineages:
                continue  # an earlier write to this key with identical open frames always precedes this one
            lineages.add(open_frames)
            by_key.setdefault(name, []).append((pos, record_id, open_frames))

        best: tuple[int, int, int, int] | None = None
        for entries in by_key.values():
            if len(entries) < 2:
                continue
            by_frame: dict[int, list[tuple[int, int, frozenset[int]]]] = {}
            for pos_b, rec_b, open_b in entries:
                for frame, branches_b in open_b:
                    earlier = by_frame.get(frame)
                    if earlier is None:
                        continue
                    for pos_a, rec_a, branches_a in earlier:
                        if best is not None and (pos_a, pos_b) >= (best[0], best[1]):
                            break
                        if branches_a.isdisjoint(branches_b):
                            best = (pos_a, pos_b, rec_a, rec_b)
                            break
                for frame, branches_b in open_b:
                    by_frame.setdefault(frame, []).append((pos_b, rec_b, branches_b))

        if best is not None:
            _, _, a, b = best
            raise ParallelWriteError(
                f"'{records[a].label}' and '{records[b].label}' both wrote '{records[a].key}' in parallel branches. "
                "Give the key a reducer (append or merge), or let one step run after the other."
            )

    # the end ----------------------------------------------------------------------------------------------------

    def _finish(self) -> dict[str, Any]:
        tokens: list[_Token] = list(self.ended)
        if self.final is not None:
            tokens.append(self.final)
            dropped = {self._id(token.node) for token in self.running.values()}
            for (join, _), queues in self.queues.items():
                if any(queues.values()):
                    dropped.add(self._id(join))
            if self.regions.active:
                dropped |= self.regions.parked()
            self.cancelled = self.run.cancelled = sorted(dropped)
        else:
            tokens.extend(self._take_waiting(lambda place: True))
        ordered = self._ordered_history(tokens)
        self._check_ordered(ordered)
        return self._replay_ordered(ordered)

    def _take_waiting(self, inside: Callable[[tuple[Any, ...]], bool]) -> list[_Token]:
        """The flows left in the queues of joins at the places `inside` accepts, taken out: those joins never fire (a
        warning each), and their flows count as ended."""
        tokens: list[_Token] = []
        for join, place in [key for key in self.queues if inside(key[1])]:
            queues = self.queues.pop((join, place))
            waiting = [queue for queue in queues.values() if queue]
            if waiting:
                node = self.activity.by_name[join]
                message = f"join '{node.label}' never fired: {len(waiting)} of {len(queues)} flows arrived"
                log.warning(message)
                self.events.emit("log", run_path=self.run.path, **self._frame_tag(), level="warning", message=message)
                for queue in waiting:
                    tokens.extend(queue)
        return tokens

    def _drop_waiting(self, inside: Callable[[tuple[Any, ...]], bool]) -> set[str]:
        """Drops the flows waiting at joins at the places `inside` accepts; returns those joins' ids."""
        dropped: set[str] = set()
        for join, place in [key for key in self.queues if inside(key[1])]:
            if any(self.queues.pop((join, place)).values()):
                dropped.add(self._id(join))
        return dropped

    # regions ----------------------------------------------------------------------------------------------------

    def _copy(self, token: _Token, lineage: Lineage) -> _Token:
        """A new flow from `token`: a copy of its state, its history so far, the given lineage (`loops`: an item)."""
        return _Token(token.node, copy.deepcopy(token.state), lineage, token.history.fork(), token.place)

    def _gather(self, tokens: Sequence[_Token], drop: Callable[[int, str], bool] | None = None) -> _Token:
        """One flow from the flows that finished in one round or item, or from a parallel for_each's items (`loops`), as
        a join makes one: the replay of their writes in scope-tree order (ParallelWriteError as at a join), without the
        records `drop(record id, key)` takes out (a for_each's own keys)."""
        if len(tokens) == 1 and drop is None:
            return tokens[0]
        ordered = self._ordered_history(tokens)
        if drop is not None:
            records = self.records
            ordered = [record for record in ordered if not drop(record, records[record].key)]
        self._check_ordered(ordered)
        return _Token(tokens[0].node, self._replay_ordered(ordered), self._gathered_lineage(tokens), _History(ordered), tokens[0].place)

    @staticmethod
    def _gathered_lineage(tokens: Sequence[_Token]) -> Lineage:
        """The lineage of the flow `_gather` makes: the lineage the flows share, with the first fork they split at closed
        (as a join closes it), so the gathered flow's later writes sort after everything their branches wrote."""
        lineages = [token.lineage for token in tokens]
        first = lineages[0]
        common = 0
        while common < len(first) and all(common < len(other) and other[common] == first[common] for other in lineages[1:]):
            common += 1
        prefix = first[:common]
        beyond = [lineage[common][0] for lineage in lineages if len(lineage) > common]
        if not beyond:
            return prefix
        return _Run._closed(prefix, max(beyond))  # the latest fork: a closed marker of it sorts after every frame at this depth

    # one step ---------------------------------------------------------------------------------------------------

    async def _task(self, token: _Token, node: Node) -> _Outcome:
        """One step of one token, through the step pipeline (`pipeline.LAYERS`): the scheduler only moves tokens. A step
        inside regions runs at its token's place (`PLACE`, in this task's own context): its events and the runs it
        starts name it."""
        if token.place:
            PLACE.set(token.place[-1].where)
        step = await pipeline.run_step(self, pipeline.Step(token, node))
        clause = step.clause
        return _Outcome(token, node, step.targets, clause.region if clause is not None else None, clause is not None)

    def _error_update(self, node: Node, clause: Catch, error: BaseException, attempts: int) -> dict[str, Any]:
        if clause.key and clause.key in self.keys:
            value = failures.error_info(error, node.kind, node.label, attempts)
            return keys_mod.write_entry(self.keys, clause.key, value)
        return {}

    def _finished(
        self,
        node: Node,
        keys: list[str],
        error: BaseException | None,
        started: float,
        after: Sequence[str] = (),
        report: Mapping[str, Any] | None = None,
        io: Mapping[str, Any] | None = None,
    ) -> None:
        """`node_finished`; `next`: target node ids the flow advances to ("__end__" for its end);
        then what the step reported (`pipeline.report`), its fields that are set, and `io` (`stepio`). Inside a frame a step's reported
        `error` is a failure it went on from (a tool failure its model is told of), as an inner step reports it."""
        goes = [self._id(target) for target in dict.fromkeys(after)] or ([END] if error is None else [])
        told = (report or {}).get("error") if self.run.frame is not None else None
        data: dict[str, Any] = {
            "node": node.id or node.name,
            "keys": keys,
            "error": str(error) if error is not None else told,
            "duration": time.perf_counter() - started,
            "next": goes,
        }
        data |= {name: value for name, value in (report or {}).items() if value is not None and name not in data}
        if io is not None:
            data["io"] = io
        self._emit("node_finished", **data)

    async def _route(self, node: Node, token: _Token) -> list[str]:
        """Where the step's token goes on: its edge, or its route's choice on the token's new state."""
        activity = self.activity
        route = activity.routes.get(node.name)
        if route is None:
            return list(activity.out.get(node.name, ()))
        chosen = await call_route(route, copy.deepcopy(token.state))
        if chosen[0] != END and chosen[0] not in activity.out.get(node.name, ()):
            raise ValueError(
                f"the route after {node.label!r} chose {chosen[0]!r}, which is not one of its ways out in «activity» {activity.name}"
            )
        return chosen


async def call_route(route: Any, state: Mapping[str, Any]) -> list[str]:
    """A route's choice: one node name or END, as a list of that one name (a constant route is its own choice). A sync
    route runs on the event loop, not in a thread like node functions: it must be quick."""
    chosen = route(state) if callable(route) else route
    if inspect.isawaitable(chosen):
        chosen = await chosen
    if chosen is None:
        raise ValueError("a route chose nothing (None); return a node name or END")
    if not isinstance(chosen, str):
        raise ValueError(f"a route chooses one node name or END, not a {type(chosen).__name__}; use a fork to run several flows")
    return [chosen]
