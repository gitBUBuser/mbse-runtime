# SPDX-License-Identifier: Apache-2.0
"""Loop and for_each regions: a body that repeats, one round after the other or once per item, at places that are not
runs."""

from __future__ import annotations

from typing import Any

from contracts.case import Group
from contracts.support import Probe, S, act, key_table, merge
from mbse_runtime.errors import ParallelWriteError, RoundsExhausted, StepLimitError
from mbse_runtime.graph import Activity, Catch, ForEach, ForEachResult, Loop, Region
from mbse_runtime.keys import Key

cases = Group("loops")
IN = "in"
KEYS = key_table(Key("items", []), Key("item", "before"), Key("i", -1), Key("d"), Key("out", []))


def looping(p: Probe, loop: Loop, *, until: int = 3, catch: tuple[Catch, ...] = (), more: Any = (), **options: Any) -> Activity:
    """a -> loop [m (head) -> s (x += 1) -> r] -> done; r goes back to m until x reaches `until`."""
    nodes = [S(p, "a"), merge("m"), S(p, "s", write=lambda s: {"x": s["x"] + 1}), S(p, "r", log=False), S(p, "done"), *more]
    return act(
        nodes,
        ("a", "m"),
        ("m", "s"),
        ("s", "r"),
        ("r", "m"),
        ("r", "done"),
        routes={"r": lambda s: "done" if s["x"] >= until else "m"},
        regions=[Region("loop", frozenset({"m", "s", "r"}), title="Tool loop", loop=loop, catch=catch)],
        **options,
    )


def each(p: Probe, spec: ForEach, *, catch: tuple[Catch, ...] = (), more: Any = (), **step: Any) -> Activity:
    """a -> for_each [w] -> done."""
    nodes = [S(p, "a"), S(p, "w", catch=catch, **step), S(p, "done"), *more]
    return act(nodes, ("a", "w"), ("w", "done"), keys=KEYS, regions=[Region("each", frozenset({"w"}), title="Each", for_each=spec)])


def items(**options: Any) -> ForEach:
    return ForEach(lambda s: s["items"], item_key="item", index_key="i", locals=("d",), results=(ForEachResult("out", "d"),), **options)


@cases.case(
    "a loop repeats its body until a guard leads out",
    rule="a round ends when its flow goes back to the head (the next round) or leaves the region (on at its way out)",
    final={"log": [IN, "a", "s", "s", "s", "done"], "x": 3, "n": 3},
    ran={"a": 1, "s": 3, "r": 3, "done": 1},
    events=[
        {"type": "node_started", "node": "s", "path": "A#1/loop#1", "round": 1, "rounds": 10},
        {"type": "node_started", "node": "s", "path": "A#1/loop#2", "round": 2, "rounds": 10},
        {"type": "node_started", "node": "s", "path": "A#1/loop#3", "round": 3, "rounds": 10},
        {"type": "node_started", "node": "done", "path": None},
    ],
)
def _(p: Probe) -> Activity:
    return looping(p, Loop("m", round_key="n"))


@cases.case(
    "rounds that run out fail the loop before another round starts",
    rule="when_rounds_run_out fail (the default): RoundsExhausted when the last round goes back; nothing of the next runs",
    error=RoundsExhausted,
    message="Tool loop used all 2 rounds: round 3 was not started (when_rounds_run_out is fail). Raise max_rounds, or end the loop sooner.",
    ran={"a": 1, "s": 2, "r": 2},
)
def _(p: Probe) -> Activity:
    return looping(p, Loop("m", max_rounds=2), until=99)


@cases.case(
    "the loop's own clause catches its rounds-exhausted failure",
    rule="a region's own failure goes to its clauses (its own, then the try regions around it), as a step's would",
    final={
        "log": [IN, "a", "s", "h"],
        "error": {
            "type": "rounds-exhausted",
            "message": "Tool loop used its only round: round 2 was not started (when_rounds_run_out is fail). Raise max_rounds, or "
            "end the loop sooner.",
            "step": "Tool loop",
            "attempts": 1,
        },
    },
    ran={"a": 1, "s": 1, "r": 1, "h": 1},
    events=[{"type": "error_caught", "node": "loop", "goto": ["h"], "error_type": "RoundsExhausted"}],
)
def _(p: Probe) -> Activity:
    return looping(p, Loop("m", max_rounds=1), until=99, catch=(Catch(("rounds-exhausted",), "h"),), more=[S(p, "h")])


@cases.case(
    "return_last warns and the flow leaves as the last round left it",
    rule="when_rounds_run_out return_last: a warn_rounds warning naming the loop; the flow goes on at the loop's way out",
    final={"log": [IN, "a", "s", "s", "done"], "x": 2},
    ran={"a": 1, "s": 2, "r": 2, "done": 1},
    events=[
        {
            "type": "log",
            "level": "warning",
            "node": "warn_rounds",
            "region": "loop",
            "round": 2,
            "rounds": 2,
            "message": "Tool loop used all 2 rounds: round 3 was not started. The flow goes on with the keys as round 2 left them.",
        }
    ],
)
def _(p: Probe) -> Activity:
    return looping(p, Loop("m", max_rounds=2, when_rounds_run_out="return_last"), until=99)


@cases.case(
    "a loop's steps count against the step limit in every round",
    rule="every step that starts counts one, in every round; the region and its head never count",
    error=StepLimitError,
    message="«activity» A reached its step limit (7 steps; Max steps per run). Raise the limit, or check for a loop that never ends.",
    ran={"a": 1, "s": 3, "r": 3},
)
def _(p: Probe) -> Activity:
    return looping(p, Loop("m"), max_steps=7)  # a, 3 x (s, r) = 7; done would be the 8th


@cases.case(
    "a sequential for_each runs its items in order and the item's own keys hold again what they held before",
    rule="one item after the other, each going on from where the one before ended; results in item order",
    state={"log": [IN], "items": [1, 2, 3]},
    final={"log": [IN, "a", "w", "w", "w", "done"], "x": 6, "out": [2, 4, 6], "item": "before", "i": -1, "d": None},
    ran={"a": 1, "w": 3, "done": 1},
    events=[
        {"type": "node_started", "node": "w", "path": "A#1/each[0]", "item": 0},
        {"type": "node_started", "node": "w", "path": "A#1/each[1]", "item": 1},
        {"type": "node_started", "node": "w", "path": "A#1/each[2]", "item": 2},
    ],
)
def _(p: Probe) -> Activity:
    return each(p, items(), write=lambda s: {"x": s["x"] + s["item"], "d": s["item"] * 2})


@cases.case(
    "a parallel for_each replays its items' writes in item order",
    rule="the items are the branches of one fork; their writes are replayed in item order, then the results",
    state={"log": [IN], "items": [1, 2, 3]},
    final={"log": [IN, "a", "w", "w", "w", "done"], "errors": [0, 1, 2], "out": [0, 10, 20], "i": -1, "d": None},
    ran={"a": 1, "w": 3, "done": 1},
)
def _(p: Probe) -> Activity:
    return each(p, items(parallel=True), write=lambda s: {"errors": [s["i"]], "d": s["i"] * 10})


@cases.case(
    "a plain key written in an item of a parallel for_each fails the run",
    rule="a parallel item may write a plain key only when it is one of the item's own (append and merge keys are free)",
    state={"log": [IN], "items": [1, 2]},
    error=ParallelWriteError,
    message="'w' wrote 'x' in an item of the parallel for_each 'Each': its items run side by side, so a plain key would keep "
    "whichever item wrote last. Give the key a reducer (append or merge), or make it one of the for_each's own keys.",
)
def _(p: Probe) -> Activity:
    return each(p, items(parallel=True), write={"x": 1})


@cases.case(
    "a caught failure whose handler lies outside a parallel for_each stops its pass",
    rule="a clause that leaves a for_each stops its pass: items not yet started never start, and no results are written",
    state={"log": [IN], "items": [1, 2, 3]},
    final={
        "log": [IN, "a", "h"],
        "out": [],
        "item": "before",
        "error": {"type": "python", "message": "w failed", "step": "w", "attempts": 1},
    },
    ran={"a": 1, "h": 1},
    events=[{"type": "region_cancelled", "node": "w", "region": "each", "cancelled": [], "path": "A#1/each[0]", "item": 0}],
)
def _(p: Probe) -> Activity:
    spec = items(parallel=True, concurrency=1)
    return each(p, spec, fail=ValueError, times=1, catch=(Catch(("any",), "h"),), more=[S(p, "h")])
