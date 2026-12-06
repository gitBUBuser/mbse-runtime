# SPDX-License-Identifier: Apache-2.0
"""Calls and teams: a call is one step of its caller and a run of its own; failures leave a callee with their own type and
step; teams count their own turns."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Any

from contracts.case import Group
from contracts.support import Probe, S, SlowTimeout, act, key_table
from mbse_runtime import compose
from mbse_runtime.errors import ParallelWriteError, StepLimitError
from mbse_runtime.graph import Activity, Catch, Node
from mbse_runtime.keys import Key

cases = Group("calls")
IN = "in"
CALLEE_KEYS = key_table(Key("p", "default", shared=False), Key("out", "", shared=False), Key("depth", 0, shared=False))
CALLER_KEYS = key_table(Key("got", "", shared=False), Key("p", "mine", shared=False), Key("depth", 0, shared=False))
LIMIT = "«activity» {name} reached its step limit ({n} steps; Max steps per run). Raise the limit, or check for a loop that never ends."
ANY = (Catch(("any",), "h"),)


def callee(nodes: list[Node], *edges: tuple[str, str], entries: tuple[str, ...] = ("i",), name: str = "B", **options: Any) -> Activity:
    return Activity(name, CALLEE_KEYS, nodes, edges=list(edges), entries=entries, **options)


def calling(
    p: Probe, name: str, target: Any, *, args: dict[str, Any] | None = None, result: tuple[str, str] | None = None, **options: Any
) -> Node:
    """A step that calls `target` (an activity, or a function returning one); `result` = (caller key, callee key)."""

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        update, final = await compose.call(target, state, args=args)
        if result:
            update[result[0]] = final.get(result[1])
        p.ran[name] += 1
        return update

    return Node(name, step, **options)


def caller(nodes: list[Node], *edges: tuple[str, str], **options: Any) -> Activity:
    return act(nodes, *edges, keys=CALLER_KEYS, **options)


@cases.case(
    "a call: shared keys flow back, the callee's locals do not",
    rule="a call is a run of its own; the caller gets the callee's changes to shared keys and the bindings it asks for",
    state={"log": [IN], "p": "mine"},
    final={"got": "done", "x": 5, "p": "mine", "visits": {"j": 1}, "log": [IN, "i", "b"]},
    ran={"a": 1, "i": 1, "j": 1, "b": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i", write={"out": "done", "x": 5}), S(p, "j", write={"visits": {"j": 1}}, log=False)], ("i", "j"))
    return caller([calling(p, "a", inner, args={"p": "given"}, result=("got", "out")), S(p, "b")], ("a", "b"))


@cases.case(
    "a failure leaves the callee with its own type and step",
    rule="a failure is tagged where it is first raised and keeps that on the way out; the calling step's clause catches it",
    final={"log": [IN, "h"], "error": {"type": "timeout", "message": "i failed", "step": "Inner", "attempts": 1}},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i", title="Inner", fail=SlowTimeout)])
    return caller([calling(p, "a", inner, title="Call", catch=ANY), S(p, "h")])


@cases.case(
    "an unguarded step's failure is reported as the calling step's",
    rule="Node.guard: a failure that was not tagged where it was raised takes the category and title of the step that called",
    final={"error": {"type": "tool", "message": "i failed", "step": "Call", "attempts": 1}},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i", title="Inner", kind="llm", guard=False, fail=ValueError)])
    return caller([calling(p, "a", inner, title="Call", kind="tool", catch=ANY), S(p, "h")])


@cases.case(
    "a parallel write inside a callee leaves it as a failure",
    rule="ParallelWriteError is raised by the join or at the callee's end, and leaves a called activity like any failure",
    error=ParallelWriteError,
    message="'i' and 'j' both wrote 'x' in parallel branches. "
    "Give the key a reducer (append or merge), or let one step run after the other.",
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "i", write={"x": 1}), S(p, "j", write={"x": 2})], entries=("i", "j"))
    return caller([calling(p, "a", inner)], entries=("a",))


@cases.case(
    "a call counts one step for its caller, whatever the callee runs",
    rule="every run counts its own steps against its own limit; a call step counts 1 for the caller",
    final={"log": [IN] + [f"s{i}" for i in range(1, 8)] + ["b"]},
    ran={"a": 1, "b": 1, **{f"s{i}": 1 for i in range(1, 8)}},
)
def _(p: Probe) -> Activity:
    names = [f"s{i}" for i in range(1, 8)]
    inner = callee([S(p, name) for name in names], *pairwise(names), entries=("s1",), max_steps=7)
    return caller([calling(p, "a", inner), S(p, "b")], ("a", "b"), max_steps=2)


@cases.case(
    "the caller's own limit still counts its own steps",
    rule="the call and the step after it are two steps of a caller whose limit is 1",
    error=StepLimitError,
    message=LIMIT.format(name="A", n=1),
    ran={"a": 1, "s1": 1},
)
def _(p: Probe) -> Activity:
    inner = callee([S(p, "s1")], entries=("s1",))
    return caller([calling(p, "a", inner), S(p, "b")], ("a", "b"), max_steps=1)


@cases.case(
    "a callee that passes its own limit fails the calling step, where a RecursionError clause catches it",
    rule="StepLimitError is a RecursionError; the callee's message names the callee and its limit",
    final={"log": [IN, "h"], "error": {"type": "python", "message": LIMIT.format(name="B", n=3), "step": "Call", "attempts": 1}},
    ran={"s1": 1, "s2": 1, "s3": 1, "h": 1},
)
def _(p: Probe) -> Activity:
    names = [f"s{i}" for i in range(1, 6)]
    inner = callee([S(p, name) for name in names], *pairwise(names), entries=("s1",), max_steps=3)
    return caller([calling(p, "a", inner, title="Call", catch=(Catch(("RecursionError",), "h"),)), S(p, "h")])


@cases.case(
    "recursion is bounded by its depth limit, and the failure names the step that hit it",
    rule="compose.call: RecursionLimitError (category recursion-limit) at depth max_depth + 1, tagged where raised",
    final={
        "error": {
            "type": "recursion-limit",
            "message": "recursion limit of «activity» R (3) reached at depth 4",
            "step": "Recurse",
            "attempts": 1,
        }
    },
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    async def recurse(state: dict[str, Any]) -> dict[str, Any]:
        update, _ = await compose.call(lambda: rec, state, max_depth=3, recursive=True)
        return update

    rec = callee([Node("i", recurse, title="Recurse")], name="R")

    async def first(state: dict[str, Any]) -> dict[str, Any]:
        update, _ = await compose.call(rec, state, max_depth=3)
        return update

    return caller([Node("a", first, catch=ANY), S(p, "h")])


# --- teams --------------------------------------------------------------------------------------------------------

TEAM_KEYS = key_table(Key("items", []), Key("item", ""), Key("summary", ""))


def member(
    p: Probe,
    name: str,
    label: str,
    process: str,
    *,
    write: dict[str, Any] | None = None,
    inner: Activity | None = None,
    pins: bool = False,
    fail: type[BaseException] | None = None,
) -> Node:
    """A team worker the way the export writes it: a result for the lead, an update, and (a map with pins) a pin."""

    async def run(state: dict[str, Any]) -> dict[str, Any]:
        if fail is not None:
            raise fail(f"{name} failed")
        update = dict(write or {})
        if inner is not None:
            _, final = await compose.call(inner, state)
            update = {"x": final["out"]}
        p.ran[name] += 1
        result = {"node": name, "worker": label, "output": str(update.get("x", state.get("item")))}
        if process != "map":
            return {**update, "team_updates": [update], "team_results": [result]}
        item = state.get("team_item", 0)
        found: dict[str, Any] = {"team_results": [{**result, "item": item}]}
        if pins:
            found["team_pins"] = [{"item": item, "node": name, "update": update}]
        return found

    return Node(name, run, title=label)


def team_activity(p: Probe, team: compose.Team, **step_options: Any) -> Activity:
    async def lead(state: dict[str, Any]) -> dict[str, Any]:
        final = await compose.run_team(team, state)
        return compose.merge_updates(final.get("team_updates", []))

    return act([Node("a", lead, title="Lead", kind="llm", **step_options), S(p, "h")], keys=TEAM_KEYS)


def aggregate(pins: bool = False) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def run(state: dict[str, Any]) -> dict[str, Any]:
        update = {"summary": compose.team_lines(state.get("team_results", []))}
        if not pins:
            return {**update, "team_updates": [update]}
        collected = compose.collect_pins([pin["update"] for pin in state.get("team_pins", [])])
        return {**update, "team_updates": [collected, update]}

    return run


def worker_set(p: Probe, process: str, pins: bool = False) -> list[Node]:
    inner = callee([S(p, "i", write={"out": "done"}, log=False)])
    return [
        member(p, "w1", "First", process, inner=inner, pins=pins),
        member(p, "w2", "Second", process, write={"x": "w2", "log": ["w2"]}, pins=pins),
    ]


def map_team(p: Probe, pins: bool, workers: list[Node] | None = None) -> compose.Team:
    return compose.Team(
        "crew", "map", workers=workers or worker_set(p, "map", pins), aggregate=aggregate(pins), over="items", item_key="item", pins=pins
    )


def _map_case(pins: bool) -> Callable[[Probe], Activity]:
    def build(p: Probe) -> Activity:
        return team_activity(p, map_team(p, pins))

    return build


MAP_LINES = "- First: done\n- Second: w2"
for items, count in ((["i1", "i2", "i3"], 3), ([], 0), ("", 0), ("single", 1)):
    for pins in (False, True):
        summary = "\n".join([MAP_LINES] * count) or "(none)"
        final: dict[str, Any] = {"summary": summary}
        if pins and count:
            final.update(x=["done", "w2"] * count, log=[IN] + ["w2"] * count)
        else:
            final.update(x=0, log=[IN])
        cases.case(
            f"a map over {items!r}{' with pins' if pins else ''}",
            rule="teams: one run per item and worker, results ordered by item then worker; an item list, nothing for None or "
            "an empty string, any other value as the only item; pins are collected per item into the lead's update",
            state={"log": [IN], "items": items},
            final=final,
            ran={"w1": count, "w2": count, "i": count},
        )(_map_case(pins))


def sequential_team(p: Probe, process: str, rounds: int = 3, picks: list[str] | None = None) -> compose.Team:
    workers = [
        member(p, "w1", "First", process, write={"x": "w1", "visits": {"w": 1}}),
        member(p, "w2", "Second", process, write={"x": "w2", "log": ["w2"]}),
    ]
    if process == "sequential":
        return compose.Team("crew", process, workers=workers, aggregate=aggregate())

    def supervisor(state: dict[str, Any]) -> dict[str, Any]:
        done = [result["node"] for result in state.get("team_results", [])]
        if len(done) >= rounds:
            return {"team_next": compose.FINISH}
        if picks is not None:
            return {"team_next": picks[len(done)] if len(done) < len(picks) else compose.FINISH}
        return {"team_next": compose.next_in_order(state, [w.name for w in workers])}

    return compose.Team("crew", process, workers=workers, aggregate=aggregate(), supervisor=supervisor, max_steps=2 * rounds + 5)


TURN = "teams: workers take turns, each seeing the writes of the last; the lead's update is their writes through the reducers"
cases.case(
    "a sequential team takes each worker once, in team order",
    rule=TURN,
    final={"x": "w2", "visits": {"w": 1}, "log": [IN, "w2"], "summary": "- First: w1\n- Second: w2"},
    ran={"w1": 1, "w2": 1},
)(lambda p: team_activity(p, sequential_team(p, "sequential")))
cases.case(
    "a hierarchical team takes its supervisor's choices until FINISH",
    rule=TURN,
    final={"x": "w2", "visits": {"w": 1}, "log": [IN, "w2"], "summary": "- First: w1\n- Second: w2"},
    ran={"w1": 1, "w2": 1},
)(lambda p: team_activity(p, sequential_team(p, "hierarchical")))
cases.case(
    "a hierarchical team may pick one worker again and again, up to its rounds",
    rule=TURN,
    final={"x": "w2", "log": [IN, "w2", "w2", "w2"], "summary": "\n".join(["- Second: w2"] * 3)},
    ran={"w2": 3},
)(lambda p: team_activity(p, sequential_team(p, "hierarchical", picks=["w2", "w2", "w2", "w1"])))
cases.case(
    "a hierarchical team stops after its rounds",
    rule=TURN,
    final={"x": "w1", "visits": {"w": 1}, "log": [IN], "summary": "- First: w1"},
    ran={"w1": 1},
)(lambda p: team_activity(p, sequential_team(p, "hierarchical", rounds=1)))


@cases.case(
    "a failing worker fails the team step, which its clause catches as the lead's",
    rule="a team worker has no clause of its own; the failure is the team step's, with the step's kind and title",
    state={"log": [IN], "items": ["i1"]},
    final={"log": [IN, "h"], "error": {"type": "llm", "message": "w failed", "step": "Lead", "attempts": 1}},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    return team_activity(p, map_team(p, False, [member(p, "w", "W", "map", fail=ValueError)]), catch=ANY)


def _stepping_team(p: Probe, max_steps: int | None = None, workers: int = 1) -> compose.Team:
    names = [f"w{i}" for i in range(workers)]
    return compose.Team(
        "crew",
        "map",
        workers=[member(p, name, name.upper(), "map") for name in names],
        aggregate=aggregate(),
        over="items",
        item_key="item",
        max_steps=max_steps,
    )


@cases.case(
    "a map counts each item x worker and the aggregation against the team's limit",
    rule="2 items x 4 workers + the aggregation = 9 turns, within the map's default of 10",
    state={"log": [IN], "items": ["i1", "i2"]},
    ran={f"w{i}": 2 for i in range(4)},
    final={"summary": "\n".join(f"- W{i}: i{n}" for n in (1, 2) for i in range(4))},
)
def _(p: Probe) -> Activity:
    return team_activity(p, _stepping_team(p, workers=4))


@cases.case(
    "a map over its limit fails with the team's name",
    rule="3 items x 4 workers = 12 turns beyond 10 raises StepLimitError before any worker starts",
    state={"log": [IN], "items": ["i1", "i2", "i3"]},
    error=StepLimitError,
    message="team crew reached its step limit (10 steps). Raise the team's max steps, or check its rounds.",
    ran={},
)
def _(p: Probe) -> Activity:
    return team_activity(p, _stepping_team(p, workers=4))


@cases.case(
    "a hierarchical team that never finishes stops at its limit",
    rule="each lead turn and each worker turn counts; the 8th turn beyond a limit of 7 raises",
    error=StepLimitError,
    message="team crew reached its step limit (7 steps). Raise the team's max steps, or check its rounds.",
)
def _(p: Probe) -> Activity:
    workers = [member(p, "a", "A", "hierarchical", write={"x": "a"})]
    team = compose.Team(
        "crew", "hierarchical", workers=workers, aggregate=aggregate(), max_steps=7, supervisor=lambda state: {"team_next": "a"}
    )
    return team_activity(p, team)
