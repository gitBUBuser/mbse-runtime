# SPDX-License-Identifier: Apache-2.0
"""The step limit as a matrix: a run succeeds iff the steps of THAT run are within its own limit.

Rule: every step that starts counts 1 (a router too, a control node never, a retry never); a call step counts 1 for its
caller and the callee counts its own steps against its own limit; a wait for a person (an approval) or for the debugger
(a breakpoint) never resets anything. The failure is StepLimitError with the step limit's message (`TEXT`). Nothing here is read from a run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

from contracts.case import Group
from contracts.support import KEYS, Probe, S, act, fork, join, key_table
from mbse_runtime import approvals, compose, context, scheduler
from mbse_runtime.errors import StepLimitError
from mbse_runtime.graph import Activity, Node, Retry
from mbse_runtime.keys import Key

TEAM_KEYS = key_table(Key("items", []), Key("item", ""))

LENGTHS = range(1, 7)
LIMITS = range(1, 6)
PLACEMENTS = ("top", "called", "caller", "team")
WAITS = ("none", "approval", "breakpoint")
TEXT = "«activity» {name} reached its step limit ({n} steps; Max steps per run). Raise the limit, or check for a loop that never ends."


def positions(length: int, wait: str) -> Sequence[int | None]:
    """Where the wait is: nowhere, at the first step, in the middle, at the last (one entry when they coincide)."""
    if wait == "none":
        return [None]
    return sorted({0, length // 2, length - 1})


def chain(prefix: str, length: int, limit: int, wait: str, at: int | None, call: Activity | None = None) -> Activity:
    """`length` steps `<prefix>0..`; the step `at` waits (the last one then calls `call`, when given)."""
    names = [f"{prefix}{i}" for i in range(length)]

    def step(index: int, name: str) -> Node:
        async def body(state: dict[str, Any]) -> dict[str, Any]:
            if wait == "approval" and index == at:
                await approvals.ask(name, name, "go on?", default="yes")
            if call is not None and index == length - 1:
                update, _ = await compose.call(call, state)
                return update
            return {}

        return Node(name, body)

    return Activity(
        prefix.upper(), KEYS, [step(i, n) for i, n in enumerate(names)], edges=list(pairwise(names)), entries=(names[0],), max_steps=limit
    )


def build(placement: str, length: int, limit: int, wait: str, at: int | None) -> tuple[Activity, str, str]:
    """(the activity to run, the name of the activity that must hit its limit when length > limit, the step to hold)."""
    held = f"{'t' if placement in ('top', 'caller') else 'c'}{at}"
    if placement == "top":
        return chain("t", length, limit, wait, at), "T", held
    if placement == "caller":
        inner = chain("c", 3, 3, "none", None)
        return chain("t", length, limit, wait, at, call=inner), "T", held
    inner = chain("c", length, limit, wait, at)
    if placement == "called":
        return (
            Activity(
                "O",
                KEYS,
                [Node("pre", lambda s: {}), Node("call", _calls(inner)), Node("post", lambda s: {})],
                edges=[("pre", "call"), ("call", "post")],
                entries=("pre",),
                max_steps=3,
            ),
            "C",
            held,
        )

    async def worker(state: dict[str, Any]) -> dict[str, Any]:
        await compose.call(inner, state)
        return {"team_results": [{"node": "w", "worker": "W", "output": ""}]}

    team = compose.Team("crew", "map", [Node("w", worker)], lambda state: {"team_updates": [{}]}, over="items", item_key="item")

    async def lead(state: dict[str, Any]) -> dict[str, Any]:
        await compose.run_team(team, {**state, "items": [1]})
        return {}

    return Activity("O", TEAM_KEYS, [Node("lead", lead)], entries=("lead",), max_steps=1), "C", held


def _calls(inner: Activity) -> Callable[[dict[str, Any]], Any]:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        update, _ = await compose.call(inner, state)
        return update

    return step


def run(placement: str, length: int, limit: int, wait: str, at: int | None) -> str | None:
    """Runs one cell on the current runtime and returns what is wrong with its outcome, or None."""
    act, hit, held = build(placement, length, limit, wait, at)
    rt = context.runtime()
    rt.debug.set_breakpoints([held] if wait == "breakpoint" else [])

    async def main() -> Any:
        task = asyncio.ensure_future(scheduler.run_activity(rt, act, {}))
        while not task.done():
            if rt.debug.held:
                rt.debug.resume()
            await asyncio.sleep(0)
        return await task

    try:
        asyncio.run(main())
    except StepLimitError as error:
        if length <= limit:
            return f"failed within its limit: {error}"
        wanted = TEXT.format(name=hit, n=limit)
        return None if str(error) == wanted else f"message {str(error)!r}, expected {wanted!r}"
    except Exception as error:
        return f"failed with {type(error).__name__}: {error}"
    return f"succeeded with {length} steps over its limit of {limit}" if length > limit else None


# --- named cases (the matrix above covers waits and nesting) ---------------------------------------------------------------

cases = Group("limits")
RULE = "every step that starts counts 1, so a chain of L steps under a limit of N runs iff L <= N"


def _chain(p: Probe, length: int, limit: int) -> Activity:
    names = [f"s{i}" for i in range(1, length + 1)]
    return act([S(p, n) for n in names], *pairwise(names), entries=("s1",), max_steps=limit)


def _fixed_chain(length: int, limit: int) -> Callable[[Probe], Activity]:
    def build(p: Probe) -> Activity:
        return _chain(p, length, limit)

    return build


for _length in range(1, 6):
    if _length <= 4:
        cases.case(f"a chain of {_length} under a limit of 4 runs", rule=RULE, ran={f"s{i}": 1 for i in range(1, _length + 1)})(
            _fixed_chain(_length, 4)
        )
    else:
        cases.case(
            "a chain of 5 under a limit of 4 stops before its fifth step",
            rule=RULE,
            error=StepLimitError,
            message=TEXT.format(name="A", n=4),
            ran={f"s{i}": 1 for i in range(1, 5)},
        )(_fixed_chain(5, 4))


@cases.case(
    "a retry does not count as a step",
    rule="a step counts once however often it is tried",
    ran={"a": 1, "b": 1},
    final={"log": ["a", "b"]},
    state={},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError, times=2, retry=Retry(3, 0.0, 1.0)), S(p, "b")], ("a", "b"), max_steps=2)


@cases.case(
    "control nodes never count, a router does",
    rule="a fork, a join and a merge are not steps; each step that starts is one, a router among them",
    ran={"a": 1, "b": 1, "r": 1},
    final={"log": ["a", "b", "r"]},
    state={},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a"), S(p, "b"), join("j"), S(p, "r")]
    return act(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "r"), entries=("f",), max_steps=3)


@cases.case(
    "a run that needs one step more than its limit fails at that step",
    rule="the step that would start beyond the limit raises StepLimitError, and no clause of its own catches it",
    error=StepLimitError,
    message=TEXT.format(name="A", n=3),
    ran={"a": 1, "b": 1, "r": 1},
)
def _(p: Probe) -> Activity:
    from mbse_runtime.graph import END, Catch

    nodes = [fork("f"), S(p, "a"), S(p, "b"), join("j"), S(p, "r"), S(p, "z", catch=(Catch(("any",), END),))]
    return act(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "r"), ("r", "z"), entries=("f",), max_steps=3)
