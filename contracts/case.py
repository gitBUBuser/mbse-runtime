# SPDX-License-Identifier: Apache-2.0
"""A contract case is data: how to build an activity, what to run it on, and what the rules say must come out.

    @cases.case("fork/join: appends in branch order", rule="append keys concatenate in branch order",
                final={"log": ["in", "a", "b"]}, ran={"a": 1, "b": 1})
    def _(p):
        return act(...)          # p is the case's Probe

What is checked (only what a case states): the final state of the keys it lists (`final`), keys that must not exist
(`absent`), how often each step's body completed (`ran`, exact: a step not listed ran 0 times), the failure (`error`: its
class, `message`: its exact text), the events (`events`: these events in this order, each matching on the fields given,
others may lie between; `exact=True`: exactly these among the events of the types named) and the debug pauses (`paused`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from contracts.support import START, Probe
from mbse_runtime import context, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import RunInfo
from mbse_runtime.graph import Activity


@dataclass(frozen=True)
class Case:
    id: str
    rule: str
    build: Callable[[Probe], Activity]
    state: Mapping[str, Any] = field(default_factory=lambda: dict(START))
    entry: tuple[str, ...] | None = None
    nested: bool = False  # run as a called activity (its run_started / run_finished events exist)
    breakpoints: tuple[str, ...] = ()  # held by the debug controller; a driver releases every step it holds
    final: Mapping[str, Any] | None = None
    absent: Sequence[str] = ()
    ran: Mapping[str, int] | None = None
    error: type[BaseException] | None = None
    message: str | None = None
    events: Sequence[Mapping[str, Any]] | None = None
    exact: bool = False
    paused: Sequence[tuple[str, str]] | None = None  # (node, reason) in order


class Group:
    """The cases of one area; `@group.case(...)` registers the decorated builder."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.cases: list[Case] = []

    def case(self, name: str, *, rule: str, **expected: Any) -> Callable[[Callable[[Probe], Activity]], Callable[[Probe], Activity]]:
        def register(build: Callable[[Probe], Activity]) -> Callable[[Probe], Activity]:
            self.cases.append(Case(f"{self.name}/{name}", rule, build, **expected))
            return build

        return register


@dataclass
class Result:
    final: dict[str, Any] | None
    error: BaseException | None
    events: list[dict[str, Any]]
    probe: Probe


def run_case(case: Case) -> Result:
    """Runs the case on the current test runtime."""
    probe = Probe()
    rt = context.runtime()
    act = case.build(probe)
    events: list[dict[str, Any]] = []
    rt.events.add_sink(events.append)
    if case.breakpoints:
        rt.debug.set_breakpoints(case.breakpoints)

    async def go() -> dict[str, Any]:
        if case.nested:
            info = RunInfo(path=f"{act.name}#1/x", activity=act.name, depth=1)
            return await scheduler.execute(rt, act, case.state, run=info, entry=case.entry)
        return await scheduler.run_activity(rt, act, case.state, entry=case.entry)

    async def main() -> dict[str, Any]:
        if not case.breakpoints:
            return await go()
        task = asyncio.ensure_future(go())
        while not task.done():  # the driver: whatever the controller holds is released
            if rt.debug.held:
                rt.debug.resume()
            await asyncio.sleep(POLL)
        return await task

    try:
        return Result(asyncio.run(main()), None, events, probe)
    except Exception as error:
        return Result(None, error, events, probe)


def _matches(event: Mapping[str, Any], wanted: Mapping[str, Any]) -> bool:
    return all(event.get(name) == value for name, value in wanted.items())


def problems(case: Case, result: Result) -> list[str]:
    """What differs from the case's expectation; [] when it holds."""
    found: list[str] = []
    if case.error is None:
        if result.error is not None:
            found.append(f"the run failed with {type(result.error).__name__}: {result.error}")
    elif result.error is None:
        found.append(f"expected {case.error.__name__}, the run succeeded with {result.final}")
    else:
        if type(result.error) is not case.error:
            found.append(f"expected {case.error.__name__}, got {type(result.error).__name__}: {result.error}")
        if case.message is not None and str(result.error) != case.message:
            found.append(f"message:\n  expected {case.message!r}\n  got      {str(result.error)!r}")
    final = result.final
    if final is not None:
        for name, value in (case.final or {}).items():
            if final.get(name) != value:
                found.append(f"{name}: expected {value!r}, got {final.get(name)!r}")
        found += [f"{name} must not be in the state" for name in case.absent if name in final]
    if case.ran is not None:
        actual = {name: count for name, count in result.probe.ran.items() if count}
        wanted = {name: count for name, count in case.ran.items() if count}
        if actual != wanted:
            found.append(f"steps run: expected {dict(sorted(wanted.items()))}, got {dict(sorted(actual.items()))}")
    if case.events is not None:
        found += _event_problems(case, result.events)
    if case.paused is not None:
        actual_paused = [(e["node"], e["reason"]) for e in result.events if e["type"] == "paused"]
        if actual_paused != list(case.paused):
            found.append(f"paused: expected {list(case.paused)}, got {actual_paused}")
    return found


def _event_problems(case: Case, events: list[dict[str, Any]]) -> list[str]:
    wanted = list(case.events or ())
    kinds = {event["type"] for event in wanted}
    seen = [event for event in events if event["type"] in kinds]
    if case.exact:
        shown = [{name: event.get(name) for name in wanted_one} for event, wanted_one in zip(seen, wanted, strict=False)]
        if len(seen) != len(wanted) or shown != wanted:
            return [f"events: expected exactly {wanted}, got {[_short(e, wanted) for e in seen]}"]
        return []
    at = 0
    for number, one in enumerate(wanted):
        while at < len(seen) and not _matches(seen[at], one):
            at += 1
        if at == len(seen):
            return [f"event {number} {one} did not come (in this order) among {[_short(e, wanted) for e in seen]}"]
        at += 1
    return []


def _short(event: Mapping[str, Any], wanted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    names = {name for one in wanted for name in one}
    return {name: event.get(name) for name in names}
