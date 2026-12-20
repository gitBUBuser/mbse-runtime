# SPDX-License-Identifier: Apache-2.0
"""Bounded repetition: the round count every loop shares, and the loop and for_each regions of an activity.

The round count (`Rounds`, `max_rounds`, `used`, `ran_out`) is one implementation for an agent's tool loop
(llm/agent.py) and the loop region: one default (`llm/defaults.MAX_ROUNDS`), one check of a round limit, one warning
when the rounds run out (a `log` warning, node `warn_rounds`, `round` = `rounds`).

Regions (`graph.Region` with `loop` or `for_each`) are run by `Regions`, which the scheduler calls when a flow moves.
A region is not a step: it starts no task, never counts against the step limit, passes no debug gate, and reports only
its writes (`state`), its head's `flow`, its warning and its own failures (`error_caught`, `region_cancelled`). The steps
inside are ordinary steps in every round and item: the gate, pace, hooks, retry, clauses and the step limit apply to
each.

Places: a flow inside regions carries one segment per pass it is in, outermost first (`context.Place`): round k of the
loop `loop` is "loop#k" (from 1), item i of the for_each `tool_calls` is "tool_calls[i]" (from 0). The events of a step
at a place carry it (`path`, and `round` / `rounds` / `item`); a run or an agent turn started there begins at it
(`context.place_path`). A round or an item is a place, never a run.

A loop:
- A flow enters at the head: `max_rounds` (default 10) and `when_rounds_run_out` (default fail) are read on its state,
  `round_key` is set to 1, and round 1 starts at the head.
- A round ends once none of its flows runs a step: each went back to the head (a back edge), left the loop, or ended
  inside. Several are joined as a join joins them (the replay of their writes, ParallelWriteError); flows that both
  went back and left fail the loop.
- Back: the next round starts at the head (`round_key` = k + 1). When round `max_rounds` went back, nothing of another
  round runs: fail raises RoundsExhausted (category rounds-exhausted); return_last writes a `log` warning (node
  `warn_rounds`, `region`, `round` = `rounds`) and the flow leaves the loop as the last round left it. Both name the
  loop, or inside a frame the step the frame acts as ("Writer used all 2 rounds: ...").
- Left: the flow goes on at the loop's way out. Ended: so does the flow.

A for_each:
- A flow enters at the body's first node: `items` (a list; null = none) and, for a parallel one, `concurrency` are read;
  an empty list goes straight on, with empty results.
- Each item starts with its own keys set: `item_key` (the item), `index_key` (its index) and `locals` (their defaults).
  Sequential: one item after the other, each going on from where the one before ended. Parallel: the items are the
  branches of one fork, at most `concurrency` (and limits.map_concurrency) at once, the next starting as one ends; their
  writes are replayed in item order, and a step may write a plain key only when it is one of the item's own (else
  ParallelWriteError; the loader refuses such models).
- An item ends once none of its flows runs a step. After the last one the item's own keys hold again what they held
  before, each result gets the list of the items' values, and the flow goes on at the way out.

Failures: a step's failure inside a region goes to its own clauses, as anywhere. A clause (a step's or a region's) whose
handler lies outside a loop or for_each stops that pass: its other flows are cancelled (`region_cancelled`), a for_each
writes no results, and the flow leaves with the item's own keys as they were before the for_each. A
region's own failure (rounds that run out with fail, a `max_rounds`, policy, `items` or `concurrency` it cannot use)
goes to the region's clauses (`Region.catch`: its own, then the try regions around it) as a step's failure would; when
none takes it, the run fails. An activity final ends the run: the flows waiting in a region are dropped.
"""

from __future__ import annotations

import copy
import logging
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from mbse_runtime import failures
from mbse_runtime import keys as keys_mod
from mbse_runtime.context import Place
from mbse_runtime.errors import ParallelWriteError, RoundsExhausted
from mbse_runtime.graph import END, Catch, Gate, Region
from mbse_runtime.llm import defaults

log = logging.getLogger("mbse_runtime.loops")

WARN_ROUNDS = "warn_rounds"
"""The `node` of the warning when a loop's rounds run out."""

POLICIES = ("fail", "return_last")
"""What a loop does when its flow goes back after the last round (`when_rounds_run_out`)."""


# --- the round count ---------------------------------------------------------------------------------------------------


class Rounds:
    """The rounds of one loop: 1 to `most` (an agent's tool loop: its model calls; a loop region: its rounds)."""

    def __init__(self, most: int) -> None:
        self.most = most

    def __iter__(self) -> Iterator[int]:
        return iter(range(1, self.most + 1))

    def last(self, number: int) -> bool:
        """Whether round `number` is the last one: another would run out."""
        return number >= self.most


def max_rounds(value: Any, where: str = "") -> int:
    """A round limit: `value` (a whole number of at least 1, not a bool), or the default (10) when it is None."""
    if value is None:
        return defaults.MAX_ROUNDS
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}max_rounds is {value!r}: it is a whole number of at least 1")
    return value


def used(rounds: int, noun: str = "round") -> str:
    """ "its only round" or "all 10 rounds" (noun "tool round" for an agent's tool loop)."""
    return f"its only {noun}" if rounds == 1 else f"all {rounds} {noun}s"


def ran_out(
    events: Any,
    *,
    run_path: str,
    title: str,
    rounds: int,
    then: str,
    noun: str = "round",
    frame: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
    logger: logging.Logger = log,
) -> str:
    """The warning when a loop used all its rounds: "<title> used all <n> <noun>s: <then>", logged at INFO and sent as a
    `log` warning on `run_path` (node `warn_rounds`, `round` = `rounds`; `frame` before them and `extra` after them, as
    given). Returns it."""
    message = f"{title} used {used(rounds, noun)}: {then}"
    logger.info(message)
    data: dict[str, Any] = {"level": "warning", "message": message}
    if frame is not None:
        data["frame"] = dict(frame)
    data |= {"node": WARN_ROUNDS, "round": rounds, "rounds": rounds, **(extra or {})}
    events.emit("log", run_path=run_path, **data)
    return message


# --- regions -----------------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Seg:
    """One round of a loop's pass, or one item of a for_each's pass: a segment of the place of the flows in it, and the
    flows that finished in it (until it ends)."""

    owner: _Pass
    index: int
    where: Place
    back: list[tuple[Any, str | None]] = field(default_factory=list)  # (flow, source): went back to the loop's head
    out: list[tuple[Any, str | None]] = field(default_factory=list)  # (flow, source): left the region
    ended: list[Any] = field(default_factory=list)  # flows that ended inside


@dataclass(eq=False)
class _Pass:
    """One flow's pass through a loop or a for_each, from its entry until it leaves."""

    region: Region
    gate: Gate
    outer: tuple[_Seg, ...]  # the place the region is at
    lineage: Any  # the entering flow's lineage

    def segs(self) -> list[_Seg]:
        """The rounds or items that run now."""
        return []


@dataclass(eq=False)
class _LoopPass(_Pass):
    rounds: Rounds = field(default_factory=lambda: Rounds(defaults.MAX_ROUNDS))
    policy: str = "fail"
    head: str = ""
    current: _Seg | None = None

    def segs(self) -> list[_Seg]:
        return [self.current] if self.current is not None else []


@dataclass(eq=False)
class _EachPass(_Pass):
    items: list[Any] = field(default_factory=list[Any])
    parallel: bool = False
    limit: int | None = None  # parallel: items at once (None = all)
    entry: str = ""
    source: str | None = None
    base: Any = None  # the entering flow (scheduler._Token)
    first: int = 0  # the first record of the pass: an item's own keys written from here on are the item's
    frame: int = 0  # parallel: the fork frame whose branches the items are
    pending: deque[int] = field(default_factory=deque[int])
    running: list[_Seg] = field(default_factory=list[_Seg])
    done: dict[int, Any] = field(default_factory=dict[int, Any])  # item -> its flow when it ended
    values: dict[int, list[Any]] = field(default_factory=dict[int, list[Any]])  # item -> its result values

    def segs(self) -> list[_Seg]:
        return list(self.running)


def where(place: tuple[Any, ...]) -> Place | None:
    """The `Place` of a flow's place (a tuple of segments), None outside regions."""
    return place[-1].where if place else None


def _place_of(
    outer: tuple[_Seg, ...], text: str, *, round_no: int | None = None, rounds: int | None = None, item: int | None = None
) -> Place:
    base = where(outer)
    segments = (*(base.segments if base is not None else ()), text)
    if base is not None:
        if round_no is None:
            round_no, rounds = base.round, base.rounds
        if item is None:
            item = base.item
    return Place(segments, round_no, rounds, item)


def _read(value: Any, state: Mapping[str, Any]) -> Any:
    """A region's input: `fn(state)` for a function (a ValueRef), else the value itself."""
    return value(copy.deepcopy(dict(state))) if callable(value) else value


def _policy(value: Any, label: str) -> str:
    if value is None:
        return "fail"
    if value not in POLICIES:
        raise ValueError(f"{label}: when_rounds_run_out is {value!r}: it is fail or return_last")
    return str(value)


def _items(value: Any, label: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label}: items is a {type(value).__name__}, not a list")
    found: list[Any] = list(value)
    return found


def _at_least_one(value: Any, label: str, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label}: {what} is {value!r}: it is a whole number of at least 1")
    return value


class Regions:
    """The loop and for_each regions of one run of an activity (see the module docstring). `run` is the scheduler's
    run: the scheduler calls `crossing` when a flow moves, `ended` when one ends at a flow final, `settle` after it moved
    flows, `escape` when a caught failure leaves regions, `check_write` before a write inside a region is committed,
    `same_pass` / `cancel_inside` when a try region is cancelled and `parked` when an activity final ends the run."""

    def __init__(self, run: Any) -> None:
        self._run = run
        self.active = bool(run.activity.gates)  # only an activity with loop or for_each regions needs any of this
        self._open: list[_Pass] = []
        self._entering: deque[tuple[Any, Region, str, str | None]] = deque()  # (flow, region, node, source)
        self._failed: deque[tuple[Region, Any, Exception]] = deque()  # (region, its flow, its failure)

    # --- moving flows (sync: called while the scheduler moves tokens) ----------------------------------------------

    def crossing(self, token: Any, name: str, source: str | None) -> bool:
        """Whether the flow's move to `name` crosses a loop's or for_each's edge. If it does, the region takes the flow:
        it waits at the end of its round or item (it went back to the head, left the region, or ended), or it waits to
        enter a region (`settle` lets it in)."""
        place: tuple[_Seg, ...] = token.place
        if place:
            seg = place[-1]
            region = seg.owner.region
            if name == END:
                seg.ended.append(token)
                return True
            if name not in region.nodes:
                token.node = name
                seg.out.append((token, source))
                return True
            if region.loop is not None and name == region.loop.head:
                token.node = name
                seg.back.append((token, source))
                return True
        scopes: tuple[Region, ...] = self._run.activity.scopes.get(name, ())
        if len(scopes) > len(place):
            token.node = name
            self._entering.append((token, scopes[len(place)], name, source))
            return True
        return False

    def ended(self, token: Any) -> None:
        """A flow inside a region reached a flow final."""
        token.place[-1].ended.append(token)

    def check_write(self, token: Any, label: str, update: Mapping[str, Any], goto: str | None = None) -> None:
        """Refuses a write to a plain key from an item of a parallel for_each, unless the key is one of the item's own
        (of that for_each or one inside it): its items run side by side, so the key would keep whichever wrote last.
        A caught error's key whose handler `goto` lies outside the for_each is the one write of its pass (the clause
        stops the other items), so it may be any key."""
        keys = self._run.keys
        own: set[str] = set()
        for seg in reversed(token.place):  # innermost first: the own keys of the items the flow is in, so far
            owner = seg.owner
            if not isinstance(owner, _EachPass):
                continue
            each = owner.region.for_each
            if each is not None:
                own |= each.own
            if not owner.parallel or (goto is not None and goto != END and goto not in owner.region.nodes):
                continue
            for name in update:
                key = keys.get(name)
                if key is not None and key.reducer == "last" and name not in own:
                    raise ParallelWriteError(
                        f"{label!r} wrote {name!r} in an item of the parallel for_each {owner.region.label!r}: its items run side "
                        "by side, so a plain key would keep whichever item wrote last. Give the key a reducer (append or merge), "
                        "or make it one of the for_each's own keys."
                    )

    def same_pass(self, region: Region, token: Any) -> Callable[[tuple[Any, ...]], bool]:
        """Whether a place is in the same passes as `token`'s of the loops and for_each regions around `region` (a try
        region's clause cancels only the flows of its own round or item)."""
        depth = len(self._run.activity.around.get(region.name, ()))
        mine: tuple[Any, ...] = token.place[:depth]
        return lambda place: place[:depth] == mine

    def parked(self) -> set[str]:
        """The node ids of the flows waiting in regions (an activity final drops them)."""
        run = self._run
        found: set[str] = set()
        for each in self._open:
            for seg in each.segs():
                found |= {run._id(token.node) for token, _ in (*seg.back, *seg.out)}
            if isinstance(each, _EachPass):
                found |= {run._id(token.node) for token in each.done.values()}
        return found

    # --- after the moves (async: the scheduler awaits it before it waits for steps again) --------------------------------

    async def settle(self) -> None:
        """Lets waiting flows into their regions, handles the regions' failures, and ends every round and item none of
        whose flows runs a step any more (innermost first), until nothing changes."""
        run = self._run
        while run.final is None:
            if self._entering:
                token, region, name, source = self._entering.popleft()
                await self._enter(token, region, name, source)
            elif self._failed:
                region, token, error = self._failed.popleft()
                self._tag(region, token, error)
                clause = self._clause(region, error)
                if clause is None:
                    raise error
                await self._handle(region, token, error, clause)
            else:
                seg = self._quiet()
                if seg is None:
                    return
                self._end(seg)

    async def escape(self, token: Any, node: str, goto: str) -> None:
        """A step's clause caught its failure and its handler `goto` lies outside loops or for_each regions the step ran
        in: those passes stop, innermost first (their other flows are cancelled, a for_each writes no results:
        `region_cancelled`, naming the step `node`), and the flow leaves them, each for_each's own keys holding again
        what they held before it."""
        if goto == END:
            return  # the flow ends where it is
        place: tuple[_Seg, ...] = token.place
        keep = len(place)
        while keep and goto not in place[keep - 1].owner.region.nodes:
            keep -= 1
        if keep == len(place):
            return
        before = dict(token.state)
        for seg in reversed(place[keep:]):
            owner = seg.owner
            dropped = await self._cancel(owner, token)
            self._run._emit("region_cancelled", at=seg.where, node=node, region=owner.region.name, cancelled=sorted(dropped))
            if isinstance(owner, _EachPass):
                self._restore(owner, token)
                self._leave(owner, token)
        token.place = place[:keep]
        changed = [name for name in self._run.keys if token.state.get(name) != before.get(name)]
        if changed:
            self._run._emit_state(token.state, changed, at=where(token.place))

    def _restore(self, each: _EachPass, token: Any) -> None:
        """The flow leaves the for_each in the middle of an item: the item's own keys hold again what they held before."""
        spec = each.region.for_each
        own = spec.own if spec is not None else frozenset[str]()
        if own:
            first = each.first
            restored = self._run._gather([token], drop=lambda record, key: record >= first and key in own)
            token.state, token.history = restored.state, restored.history

    def _leave(self, each: _EachPass, token: Any) -> None:
        """The flow leaves a parallel for_each (after its last item, or stopped mid-item by a clause whose handler lies
        outside): the fork its items are the branches of is closed on the flow's lineage, as a join closes one, so the
        flow's later writes sort after every item's and no open fork is left behind (in a loop: round after round)."""
        if each.parallel and each.frame:
            token.lineage = self._run._closed(each.lineage, each.frame)

    async def cancel_inside(self, region: Region, token: Any) -> set[str]:
        """A try region's clause cancels it: the loop and for_each passes inside it (in the catching flow's passes) stop
        too. Returns the node ids of their flows."""
        same = self.same_pass(region, token)
        dropped: set[str] = set()
        for each in [p for p in self._open if p.region.nodes <= region.nodes and same(p.outer)]:
            dropped |= await self._cancel(each, token)
        return dropped

    # --- entering ----------------------------------------------------------------------------------------------------

    async def _enter(self, token: Any, region: Region, name: str, source: str | None) -> None:
        """A flow enters a loop at its head or a for_each at its body's first node `name`: the region reads its inputs
        (a value it cannot use is its own failure) and starts round 1 or its items."""
        gate: Gate = self._run.activity.gates[region.name]
        try:
            opened = self._open_pass(region, gate, token, name, source)
        except Exception as error:  # the region's own failure: its clauses (none takes it: the run fails)
            self._tag(region, token, error)
            clause = self._clause(region, error)
            if clause is None:
                raise
            await self._handle(region, token, error, clause)
            return
        if isinstance(opened, _LoopPass):
            self._open.append(opened)
            self._round(opened, token, 1)
        elif isinstance(opened, _EachPass):
            self._enter_items(opened, token)

    def _open_pass(self, region: Region, gate: Gate, token: Any, name: str, source: str | None) -> _Pass:
        """The pass a flow starts, its inputs read on the flow's state: a loop's round limit and policy, a for_each's
        items and, for a parallel one, how many run at once (None: all)."""
        label = region.label
        state = token.state
        if region.loop is not None:
            rounds = Rounds(max_rounds(_read(region.loop.max_rounds, state), f"{label}: "))
            policy = _policy(_read(region.loop.when_rounds_run_out, state), label)
            return _LoopPass(region, gate, token.place, token.lineage, rounds, policy, region.loop.head)
        spec = region.for_each
        if spec is None:  # intentional: `crossing` hands over loops and for_each regions only
            return _Pass(region, gate, token.place, token.lineage)
        items = _items(_read(spec.items, state), label)
        limit: int | None = None
        if spec.parallel:
            own = None if spec.concurrency is None else _at_least_one(_read(spec.concurrency, state), label, "concurrency")
            from mbse_runtime.compose import map_concurrency  # compose imports the scheduler, which imports this module

            caps = [cap for cap in (own, map_concurrency(self._run.rt)) if cap is not None]
            limit = min(caps) if caps else None
        each = _EachPass(region, gate, token.place, token.lineage, items, spec.parallel, limit, name, source, token)
        each.first = len(self._run.records)
        each.pending.extend(range(len(items)))
        return each

    def _limit_of(self, each: _EachPass) -> int:
        return 1 if not each.parallel else (each.limit or len(each.items))

    def _enter_items(self, each: _EachPass, token: Any) -> None:
        run = self._run
        if not each.items:  # nothing to do: on at once, with empty results
            self._finish_items(each, [])
            return
        self._open.append(each)
        if not each.parallel:
            self._item(each, token, each.pending.popleft())
            return
        run.frames += 1
        each.frame = run.frames
        run.frame_sizes[each.frame] = len(each.items)
        self._start_items(each)

    def _start_items(self, each: _EachPass) -> None:
        """Parallel: starts pending items while fewer than its limit run, each a branch of the items' fork."""
        run = self._run
        while each.pending and len(each.running) < self._limit_of(each) and run.final is None:
            index = each.pending.popleft()
            branch = run._copy(each.base, (*each.lineage, (each.frame, frozenset({index}))))
            self._item(each, branch, index)

    def _item(self, each: _EachPass, token: Any, index: int) -> None:
        """Item `index` starts: its own keys are set, then its flow goes to the body's first node."""
        run = self._run
        region = each.region
        spec = region.for_each
        seg = _Seg(each, index, _place_of(each.outer, f"{region.name}[{index}]", item=index))
        each.running.append(seg)
        token.place = (*each.outer, seg)
        update: dict[str, Any] = {}
        if spec is not None:
            if spec.item_key:
                update[spec.item_key] = copy.deepcopy(each.items[index])
            if spec.index_key:
                update[spec.index_key] = index
            for name in spec.locals:
                update[name] = copy.deepcopy(run.keys[name].default)
        if update:
            run._write(token, region.label, update)
        run._emit_place_entry(token.state, update, at=seg.where)
        run._arrive(token, each.entry, each.source)

    def _round(self, loop: _LoopPass, token: Any, number: int) -> None:
        """Round `number` starts: `round_key` is set, then the flow passes the head."""
        run = self._run
        region = loop.region
        place = _place_of(loop.outer, f"{region.name}#{number}", round_no=number, rounds=loop.rounds.most)
        seg = _Seg(loop, number, place)
        loop.current = seg
        token.place = (*loop.outer, seg)
        key = region.loop.round_key if region.loop is not None else None
        update = {key: number} if key else {}
        if update:
            run._write(token, region.label, update)
        run._emit_place_entry(token.state, update, at=place)
        run._place(token, loop.head, None)

    # --- ending rounds and items -----------------------------------------------------------------------------------------

    def _quiet(self) -> _Seg | None:
        """A round or item none of whose flows runs a step, innermost first (a region opened later is nested deeper)."""
        live = {id(seg) for token in self._run.running.values() for seg in token.place}
        for opened in reversed(self._open):
            for seg in opened.segs():
                if id(seg) not in live:
                    return seg
        return None

    def _end(self, seg: _Seg) -> None:
        run = self._run
        stuck = run._take_waiting(lambda place: seg in place)  # joins inside it never fire now: their flows ended
        tokens = [token for token, _ in seg.back] + [token for token, _ in seg.out] + seg.ended + stuck
        owner = seg.owner
        if not tokens:  # intentional: nothing of it is left (a try region inside it cancelled every flow)
            self._close(owner)
            return
        if isinstance(owner, _LoopPass):
            self._round_ended(owner, seg, tokens)
        elif isinstance(owner, _EachPass):
            self._item_ended(owner, seg, tokens)

    def _joined(self, tokens: list[Any], at: Place) -> Any:
        """One flow from the flows of a round or item, as a join joins them (a `state` event for what changed)."""
        if len(tokens) == 1:
            return tokens[0]
        run = self._run
        joined = run._gather(tokens)
        changed = [name for name in run.keys if joined.state.get(name) != tokens[0].state.get(name)]
        if changed:
            run._emit_state(joined.state, changed, at=at)
        return joined

    def _round_ended(self, loop: _LoopPass, seg: _Seg, tokens: list[Any]) -> None:
        run = self._run
        region = loop.region
        label = region.label
        if seg.back and seg.out:
            joined = run._gather(tokens)
            self._close(loop)
            joined.place = loop.outer
            self._failed.append(
                (region, joined, ValueError(f"a round of {label} both went back to its head and left it: its flows go one way"))
            )
            return
        joined = self._joined(tokens, seg.where)
        if not seg.back:
            self._close(loop)
            joined.place = loop.outer
            run._arrive(joined, loop.gate.exit if seg.out else END, loop.gate.source)
            return
        number = seg.index
        if not loop.rounds.last(number):
            self._round(loop, joined, number + 1)
            return
        self._close(loop)  # the rounds ran out: nothing of another round runs
        joined.place = loop.outer
        frame = run.run.frame
        title = frame.acting.node.title if frame is not None else label  # in a frame: the step it acts as
        if loop.policy == "fail":
            error = RoundsExhausted(
                f"{title} used {used(number)}: round {number + 1} was not started (when_rounds_run_out is fail). "
                "Raise max_rounds, or end the loop sooner."
            )
            self._failed.append((region, joined, error))
            return
        outer = where(loop.outer)
        ran_out(
            run.events,
            run_path=run.run.path,
            title=title,
            frame=frame.fields() if frame is not None else None,
            rounds=number,
            then=f"round {number + 1} was not started. The flow goes on with the keys as round {number} left them.",
            extra={"region": region.name, **({"path": outer.path(run.run.path)} if outer is not None else {})},
        )
        run._arrive(joined, loop.gate.exit, loop.gate.source)

    def _item_ended(self, each: _EachPass, seg: _Seg, tokens: list[Any]) -> None:
        joined = self._joined(tokens, seg.where)
        spec = each.region.for_each
        each.running.remove(seg)
        each.values[seg.index] = [copy.deepcopy(joined.state.get(result.param)) for result in (spec.results if spec else ())]
        each.done[seg.index] = joined
        if not each.parallel:
            if each.pending:
                self._item(each, joined, each.pending.popleft())
            else:
                self._finish_items(each, [joined])
            return
        if each.pending:
            self._start_items(each)
        elif not each.running:
            self._finish_items(each, [each.done[index] for index in sorted(each.done)])

    def _finish_items(self, each: _EachPass, tokens: list[Any]) -> None:
        """After the last item: the item's own keys as before, the results written, on to the way out."""
        run = self._run
        spec = each.region.for_each
        self._close(each)
        own = spec.own if spec is not None else frozenset()
        first = each.first
        joined = run._gather(tokens, drop=lambda record, key: record >= first and key in own) if tokens else each.base
        self._leave(each, joined)  # one item too: a gathered single flow keeps its branch of the items' fork
        joined.place = each.outer
        update: dict[str, Any] = {}
        for number, result in enumerate(spec.results if spec else ()):
            update[result.key] = [each.values[index][number] for index in range(len(each.items))]
        if update:
            run._write(joined, each.region.label, update)
        changed = set(update)
        if tokens:
            changed |= {name for name in run.keys if joined.state.get(name) != tokens[-1].state.get(name)}
        if changed:
            run._emit_state(joined.state, changed, at=where(each.outer))
        run._arrive(joined, each.gate.exit, each.gate.source)

    def _close(self, opened: _Pass) -> None:
        if opened in self._open:
            self._open.remove(opened)

    # --- failures and cancelling -------------------------------------------------------------------------------------

    def _tag(self, region: Region, token: Any, error: BaseException) -> None:
        """Tags a region's own failure (category python unless the error names its own) with the region; inside a frame
        with the step the frame acts as and the region's full path ("<the frame's place>/<region>"), as a step's."""
        run = self._run
        frame = run.run.frame
        if frame is None:
            failures.tag(error, "python", region.label)
            return
        place = where(token.place)
        base = place.path(run.run.path) if place is not None else run.run.path
        failures.tag(error, "python", frame.acting.node.title, f"{base}/{region.name}")

    @staticmethod
    def _clause(region: Region, error: BaseException) -> Catch | None:
        """The region's first clause that takes its failure (tagged by `_tag`)."""
        return next((clause for clause in region.catch if failures.catches(error, "python", clause.types)), None)

    async def _handle(self, region: Region, token: Any, error: BaseException, clause: Catch) -> None:
        """A region's clause took its failure: the error dict is written, the passes around the region that the handler
        lies outside stop (as for a step's clause), a try region's clause cancels that region, and the flow goes on at the
        handler."""
        run = self._run
        label = region.label
        node = region.id or region.name
        update: dict[str, Any] = {}
        if clause.key and clause.key in run.keys:
            update = keys_mod.write_entry(run.keys, clause.key, failures.error_info(error, "python", label))
        run._write(token, label, update, clause.goto)
        at = where(token.place)
        run._emit(
            "error_caught",
            at=at,
            node=node,
            error=str(error),
            error_type=type(error).__name__,
            attempts=1,
            goto=[run._id(clause.goto)],
            key=clause.key or None,
            region=clause.region or None,
        )
        if update:
            run._emit_state(token.state, update, at=at)
        if token.place:  # a handler outside the loops or for_each regions around this one stops those passes too
            await self.escape(token, node, clause.goto)
        if clause.region is not None:
            await run._cancel_region(clause.region, token, node)
        run._arrive(token, clause.goto, region.name)

    async def _cancel(self, opened: _Pass, keep: Any) -> set[str]:
        """Stops a pass and the passes inside it: their running steps are cancelled and their waiting flows dropped
        (`keep`, the catching flow, stays). Returns the node ids of the flows it stopped."""
        run = self._run

        def inside(place: tuple[Any, ...]) -> bool:
            return any(seg.owner is opened for seg in place)

        stopped = [task for task, token in run.running.items() if token is not keep and inside(token.place)]
        dropped = {run._id(run.running[task].node) for task in stopped}
        await run._stop_tasks(stopped)
        dropped |= run._drop_waiting(inside)
        for gone in [p for p in self._open if p is opened or inside(p.outer)]:
            for seg in gone.segs():
                dropped |= {run._id(token.node) for token, _ in (*seg.back, *seg.out) if token is not keep}
            if isinstance(gone, _EachPass):
                dropped |= {run._id(token.node) for token in gone.done.values() if token is not keep}
            self._close(gone)
        self._entering = deque(entry for entry in self._entering if not inside(entry[0].place))
        self._failed = deque(failed for failed in self._failed if not inside(failed[1].place))
        return dropped
