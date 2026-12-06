# SPDX-License-Identifier: Apache-2.0
"""Waiting at the debug controller: breakpoints hold a step at its gate and do not change what the run does."""

from __future__ import annotations

from contracts.case import Group
from contracts.support import Probe, S, act, fork, join
from mbse_runtime.errors import StepLimitError
from mbse_runtime.graph import Activity

cases = Group("debug")
IN = "in"
LIMIT = "«activity» A reached its step limit ({n} steps; Max steps per run). Raise the limit, or check for a loop that never ends."


@cases.case(
    "a breakpoint holds its step and the run goes on once it is released",
    rule="the gate is right before a step starts; releasing it changes nothing else",
    breakpoints=("b",),
    final={"log": [IN, "a", "b", "c"]},
    ran={"a": 1, "b": 1, "c": 1},
    paused=[("b", "breakpoint")],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "b"), S(p, "c")], ("a", "b"), ("b", "c"))


@cases.case(
    "a breakpoint at the first step",
    rule="the first step has a gate like any other",
    breakpoints=("a",),
    final={"log": [IN, "a", "b"]},
    paused=[("a", "breakpoint")],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "b")], ("a", "b"))


@cases.case(
    "breakpoints in two branches hold each step once",
    rule="every step passes its own gate; a branch's gate never holds the other branch",
    breakpoints=("bb", "c"),
    final={"log": [IN, "zz", "bb", "c", "z"]},
    ran={"zz": 1, "bb": 1, "c": 1, "z": 1},
    events=[{"type": "paused", "node": "bb"}, {"type": "paused", "node": "c"}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "zz"), S(p, "bb"), S(p, "c"), join("j"), S(p, "z")]
    return act(nodes, ("f", "zz"), ("f", "bb"), ("bb", "c"), ("zz", "j"), ("c", "j"), ("j", "z"), entries=("f",))


def _loop(p: Probe, limit: int) -> Activity:
    nodes = [S(p, "a"), S(p, "b", write=lambda state: {"n": state["n"] + 1})]
    return act(nodes, ("a", "b"), ("b", "a"), routes={"b": lambda state: "a" if state["n"] < 3 else "__end__"}, max_steps=limit)


@cases.case(
    "a wait for the debugger does not reset the step count: a loop of exactly the limit succeeds",
    rule="a run succeeds iff the steps of that run are within its limit, waits or not (3 trips x 2 steps = 6)",
    breakpoints=("b",),
    final={"n": 3},
    ran={"a": 3, "b": 3},
    paused=[("b", "breakpoint")] * 3,
)
def _(p: Probe) -> Activity:
    return _loop(p, 6)


@cases.case(
    "a wait for the debugger does not reset the step count: one more trip than the limit fails",
    rule="the step that would start beyond the limit raises StepLimitError, wherever the run waited",
    breakpoints=("b",),
    error=StepLimitError,
    message=LIMIT.format(n=5),
    ran={"a": 3, "b": 2},
)
def _(p: Probe) -> Activity:
    return _loop(p, 5)
