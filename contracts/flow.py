# SPDX-License-Identifier: Apache-2.0
"""Token flow: forks, joins, merges, finals, entries, and what a run keeps at its end."""

from __future__ import annotations

from contracts.case import Group
from contracts.support import Probe, S, act, activity_final, flow_final, fork, join, merge
from mbse_runtime.errors import ParallelWriteError
from mbse_runtime.graph import Activity

cases = Group("flow")
IN = "in"


@cases.case(
    "a chain runs its steps in order",
    rule="one token moves along the one edge out of each step",
    final={"log": [IN, "a", "b", "c"]},
    ran={"a": 1, "b": 1, "c": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "b"), S(p, "c")], ("a", "b"), ("b", "c"))


@cases.case(
    "a step with no way out ends its flow",
    rule="a token that cannot move ends, and its writes are kept",
    final={"log": [IN, "a"], "x": 3},
    ran={"a": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"x": 3})])


@cases.case(
    "entries: one flow each, ended in entry order",
    rule="entries act as a virtual fork; their writes apply in entry order, never by timing",
    final={"log": [IN, "zeta", "mid", "alpha"]},
    ran={"zeta": 1, "mid": 1, "alpha": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "zeta", delay=0.03), S(p, "mid", delay=0.01), S(p, "alpha")], entries=("zeta", "mid", "alpha"))


@cases.case(
    "entry given: the run starts where it is told",
    rule="a trigger starts the nodes it targets, not the activity's entries",
    entry=("b",),
    final={"log": [IN, "b"]},
    ran={"b": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "b")], ("a", "b"))


@cases.case(
    "a merge does not wait: the step after it runs once per flow",
    rule="a merge passes on each flow that arrives; each continues on its own branch state",
    final={"log": [IN, "a", "c", "b", "b2", "c"]},
    ran={"a": 1, "b": 1, "b2": 1, "c": 2},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a"), S(p, "b"), S(p, "b2", delay=0.03), merge("m"), S(p, "c")]
    return act(nodes, ("a", "m"), ("b", "b2"), ("b2", "m"), ("m", "c"), entries=("a", "b"))


@cases.case(
    "a join waits for every incoming flow and continues once",
    rule="a join waits for all its incoming flows, then continues as one",
    final={"log": [IN, "a", "b", "b2", "c", "d"]},
    ran={"a": 1, "b": 1, "b2": 1, "c": 1, "d": 1},
    events=[{"type": "node_finished", "node": "b2"}, {"type": "flow", "node": "j", "kind": "join"}, {"type": "node_started", "node": "c"}],
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a"), S(p, "b"), S(p, "b2", delay=0.03), join("j"), S(p, "c"), S(p, "d")]
    return act(nodes, ("a", "j"), ("b", "b2"), ("b2", "j"), ("j", "c"), ("c", "d"), entries=("a", "b"))


@cases.case(
    "a join re-arms when a loop forks again",
    rule="each trip round a loop is a new fork, and its join waits for that trip's branches",
    final={"n": 3, "log": [IN] + ["a", "b", "b2", "c"] * 3},
    ran={"a": 3, "b": 3, "b2": 3, "c": 3},
)
def _(p: Probe) -> Activity:
    nodes = [
        merge("again"),
        fork("f"),
        S(p, "a"),
        S(p, "b"),
        S(p, "b2", delay=0.002),
        join("j"),
        S(p, "c", write=lambda state: {"n": state["n"] + 1}),
    ]
    edges = [("again", "f"), ("f", "a"), ("f", "b"), ("a", "j"), ("b", "b2"), ("b2", "j"), ("j", "c"), ("c", "again")]
    return act(nodes, *edges, entries=("again",), routes={"c": lambda state: "again" if state["n"] < 3 else "__end__"})


@cases.case(
    "fork and join: append, merge and plain keys",
    rule="append keys concatenate and merge keys merge in branch order, whichever branch ends first; "
    "plain keys of different branches just set",
    final={"log": [IN, "a", "b", "z"], "visits": {"k": "b", "a": 1, "b": 2}, "x": 1, "y": 2},
    ran={"a": 1, "b": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    a = S(p, "a", delay=0.03, write={"visits": {"a": 1, "k": "a"}, "x": 1})
    b = S(p, "b", write={"visits": {"b": 2, "k": "b"}, "y": 2})
    return act([fork("f"), a, b, join("j"), S(p, "z")], ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "z"), entries=("f",))


@cases.case(
    "a fork of three without a join: the ended branches' writes come in branch order",
    rule="tokens that ended keep their writes, merged when the run ends in scope-tree order",
    final={"log": [IN, "a", "b", "c"]},
    ran={"a": 1, "b": 1, "c": 1},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", delay=0.04), S(p, "b", delay=0.02), S(p, "c")]
    return act(nodes, ("f", "a"), ("f", "b"), ("f", "c"), entries=("f",))


@cases.case(
    "nested forks: branch order is a tree order",
    rule="forks nest as scopes; writes sort by fork-edge order at every level, a join's writes after its branches",
    final={"log": [IN, "p", "q", "r", "s", "t"]},
    ran={"p": 1, "q": 1, "r": 1, "s": 1, "t": 1},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f1"), fork("f2"), S(p, "p", delay=0.03), S(p, "q"), join("j2"), S(p, "r"), S(p, "s"), join("j1"), S(p, "t")]
    edges = [
        ("f1", "f2"),
        ("f1", "s"),
        ("f2", "p"),
        ("f2", "q"),
        ("p", "j2"),
        ("q", "j2"),
        ("j2", "r"),
        ("r", "j1"),
        ("s", "j1"),
        ("j1", "t"),
    ]
    return act(nodes, *edges, entries=("f1",))


def _diamond(p: Probe) -> Activity:
    nodes = [S(p, "r"), S(p, "p"), S(p, "q"), merge("m"), S(p, "z")]
    return act(
        nodes,
        ("r", "p"),
        ("r", "q"),
        ("p", "m"),
        ("q", "m"),
        ("m", "z"),
        entries=("r",),
        routes={"r": lambda state: "p" if state["x"] == 1 else "q"},
    )


@cases.case(
    "a merge after a router: one arm runs, the step after the merge once",
    rule="a router chooses one target; the merge passes the one flow on",
    state={"x": 1},
    final={"log": ["r", "p", "z"]},
    ran={"r": 1, "p": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    return _diamond(p)


@cases.case(
    "a merge after a router: the other arm",
    rule="the router's choice decides which arm runs",
    state={"x": 0},
    final={"log": ["r", "q", "z"]},
    ran={"r": 1, "q": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    return _diamond(p)


@cases.case(
    "a flow final ends one branch, a conflict with a later write surfaces at the end",
    rule="a branch that ended keeps its writes; a conflict with anything that ran in parallel raises at the run's end",
    error=ParallelWriteError,
    message="'a' and 'b2' both wrote 'x' in parallel branches. "
    "Give the key a reducer (append or merge), or let one step run after the other.",
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", write={"x": 1}), flow_final("end"), S(p, "b1", delay=0.02), S(p, "b2", write={"x": 2})]
    return act(nodes, ("f", "a"), ("f", "b1"), ("a", "end"), ("b1", "b2"), entries=("f",))


@cases.case(
    "what an ended branch wrote is kept but the rest of the run never sees it",
    rule="no token carries an ended branch's changes on; they merge into the state when the run ends",
    final={"x": 1, "y": 10, "log": [IN, "a", "b1", "b2"]},
    ran={"a": 1, "b1": 1, "b2": 1},
)
def _(p: Probe) -> Activity:
    nodes = [
        fork("f"),
        S(p, "a", write={"x": 1}),
        flow_final("end"),
        S(p, "b1", delay=0.02),
        S(p, "b2", write=lambda state: {"y": state["x"] + 10}),
    ]
    return act(nodes, ("f", "a"), ("f", "b1"), ("a", "end"), ("b1", "b2"), entries=("f",))


@cases.case(
    "an activity final ends the run at once and cancels what still runs",
    rule="first to finish wins; cancelled branches contribute nothing; run_finished lists them",
    nested=True,
    final={"log": [IN, "fast"], "y": 1},
    ran={"fast": 1},
    events=[{"type": "flow", "node": "stop", "kind": "activity_final"}, {"type": "run_finished", "error": None, "cancelled": ["slow"]}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "slow", delay=30, write={"x": 9}), S(p, "fast", write={"y": 1}), activity_final("stop")]
    return act(nodes, ("f", "slow"), ("f", "fast"), ("fast", "stop"), entries=("f",))


@cases.case(
    "an activity final keeps what branches that ended earlier wrote",
    rule="the final state is the reaching token's writes plus the buffered ones of tokens that ended before",
    final={"log": [IN, "early", "wait", "late"]},
    ran={"early": 1, "wait": 1, "late": 1},
)
def _(p: Probe) -> Activity:
    nodes = [
        fork("f"),
        S(p, "early"),
        flow_final("e"),
        S(p, "wait", delay=0.03),
        S(p, "late"),
        activity_final("stop"),
        S(p, "never", delay=30),
    ]
    edges = [("f", "early"), ("f", "wait"), ("f", "never"), ("early", "e"), ("wait", "late"), ("late", "stop")]
    return act(nodes, *edges, entries=("f",))


@cases.case(
    "a join that never fires: its waiting flows count as ended, with a warning",
    rule="tokens left in a join's queues when the run ends are ended tokens; a log warning names the join",
    final={"log": [IN, "a", "b"]},
    ran={"a": 1, "b": 1},
    events=[{"type": "log", "level": "warning", "message": "join 'Gather' never fired: 1 of 2 flows arrived"}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a"), S(p, "b"), S(p, "c"), flow_final("stop"), join("j", title="Gather"), S(p, "z")]
    edges = [("f", "a"), ("f", "b"), ("a", "j"), ("b", "stop"), ("c", "j"), ("j", "z")]
    return act(nodes, *edges, entries=("f",), routes={"b": lambda state: "stop"})
