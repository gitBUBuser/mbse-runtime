# SPDX-License-Identifier: Apache-2.0
"""Routers: a route runs after its step succeeded, on its flow's state, and chooses one node; a failing route is a
`routing` failure."""

from __future__ import annotations

from typing import Any

from contracts.case import Group
from contracts.support import Probe, S, act, fork, join, merge
from mbse_runtime.graph import END, Activity, Catch, Retry

cases = Group("routes")
IN = "in"


@cases.case(
    "a route sees what its own step wrote",
    rule="a route is evaluated after its step succeeded, on the token's new state",
    final={"log": [IN, "a", "p"]},
    ran={"a": 1, "p": 1},
)
def _(p: Probe) -> Activity:
    return act(
        [S(p, "a", write={"x": 5}), S(p, "p"), S(p, "q")],
        ("a", "p"),
        ("a", "q"),
        entries=("a",),
        routes={"a": lambda state: "p" if state["x"] == 5 else "q"},
    )


@cases.case(
    "a route does not see what a parallel branch wrote",
    rule="a branch sees only its own state, so its router decides on that",
    final={"x": 1, "log": [IN, "a", "b", "p"]},
    ran={"a": 1, "b": 1, "p": 1},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", write={"x": 1}), S(p, "b", delay=0.03), S(p, "p"), S(p, "q")]
    return act(
        nodes, ("f", "a"), ("f", "b"), ("b", "p"), ("b", "q"), entries=("f",), routes={"b": lambda state: "p" if state["x"] == 0 else "q"}
    )


@cases.case("a route to END ends the flow", rule="END ends the token like a flow final", final={"log": [IN, "a"]}, ran={"a": 1})
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "c")], routes={"a": lambda state: END})


@cases.case(
    "a route may send the flow back: a loop that counts",
    rule="a router is the one node that chooses; a step runs as often as a flow reaches it",
    final={"n": 3, "log": [IN, "a", "a", "a", "done"]},
    ran={"a": 3, "done": 1},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a", write=lambda state: {"n": state["n"] + 1}), S(p, "done")]
    return act(nodes, ("a", "a"), ("a", "done"), routes={"a": lambda state: "a" if state["n"] < 3 else "done"})


@cases.case(
    "a route is asked once per run of its step",
    rule="the route is part of the step's one success, so it runs once per execution",
    final={"n": 2},
    ran={"a": 2},
)
def _(p: Probe) -> Activity:
    def route(state: dict[str, Any]) -> str:
        p.routed["a"] += 1
        return "a" if state["n"] < 2 else END

    return act([S(p, "a", write=lambda state: {"n": state["n"] + 1})], ("a", "a"), routes={"a": route})


@cases.case(
    "a route is not asked when its step failed",
    rule="a route is evaluated only after its step succeeded",
    final={"log": [IN, "h"], "error": {"type": "python", "message": "a failed", "step": "a", "attempts": 1}},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    def route(state: dict[str, Any]) -> str:
        raise AssertionError("the route of a failed step ran")

    nodes = [S(p, "a", fail=ValueError, catch=(Catch(("any",), "h"),)), S(p, "h")]
    return act(nodes, routes={"a": route})


@cases.case(
    "a route that raises is a routing failure that its clause catches",
    rule="failure category routing; the step's clauses may catch it with routing or any",
    final={"log": [IN, "a", "h"], "error": {"type": "routing", "message": "'missing'", "step": "Decide", "attempts": 1}},
    ran={"a": 1, "h": 1},
)
def _(p: Probe) -> Activity:
    def route(state: dict[str, Any]) -> str:
        raise KeyError("missing")

    nodes = [S(p, "a", title="Decide", catch=(Catch(("routing",), "h"),)), S(p, "h")]
    return act(nodes, routes={"a": route})


@cases.case(
    "a routing failure is never retried and never runs the step again",
    rule="the route is not retried; the step ran once and its writes stand",
    final={"x": 1, "error": {"type": "routing", "message": "'missing'", "step": "a", "attempts": 1}},
    ran={"a": 1, "h": 1},
)
def _(p: Probe) -> Activity:
    def route(state: dict[str, Any]) -> str:
        raise KeyError("missing")

    nodes = [S(p, "a", write={"x": 1}, retry=Retry(3, 0.0, 1.0), catch=(Catch(("any",), "h"),)), S(p, "h")]
    return act(nodes, routes={"a": route})


@cases.case(
    "a routing failure is not a tool failure",
    rule="only routing and any clauses catch it; a clause for another category lets the run fail",
    error=KeyError,
    message="'missing'",
)
def _(p: Probe) -> Activity:
    def route(state: dict[str, Any]) -> str:
        raise KeyError("missing")

    return act([S(p, "a", catch=(Catch(("tool", "llm"), END),))], routes={"a": route})


@cases.case(
    "a route that returns a list fails at run time",
    rule="a route chooses one target; use a fork to run several flows",
    error=ValueError,
    message="a route chooses one node name or END, not a list; use a fork to run several flows",
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), S(p, "b"), S(p, "c")], ("a", "b"), ("a", "c"), routes={"a": lambda state: ["b", "c"]})


@cases.case(
    "a route that returns nothing fails at run time",
    rule="a route that chooses nothing is a routing failure",
    error=ValueError,
    message="a route chose nothing (None); return a node name or END",
)
def _(p: Probe) -> Activity:
    return act([S(p, "a")], routes={"a": lambda state: None})


@cases.case(
    "a route to an unknown node is a routing failure",
    rule="a choice that is not one of the step's edges fails the step with routing",
    final={
        "error": {
            "type": "routing",
            "message": "the route after 'a' chose 'nowhere', which is not one of its ways out in «activity» A",
            "step": "a",
            "attempts": 1,
        }
    },
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", catch=(Catch(("routing",), END),)), S(p, "b")], ("a", "b"), routes={"a": lambda state: "nowhere"})


@cases.case(
    "a route that chooses a node that is not one of its edges is a routing failure",
    rule="the edges are the step's choices; a node of the activity that is not among them fails the step with routing",
    final={
        "error": {
            "type": "routing",
            "message": "the route after 'a' chose 'c', which is not one of its ways out in «activity» A",
            "step": "a",
            "attempts": 1,
        }
    },
    ran={"a": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", catch=(Catch(("routing",), END),)), S(p, "b"), S(p, "c")], ("a", "b"), routes={"a": lambda state: "c"})


@cases.case(
    "a route may choose a control node",
    rule="a router's targets are nodes; a merge after a router passes the flow on",
    final={"log": [IN, "a", "z"]},
    ran={"a": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a"), merge("m"), S(p, "z")], ("a", "m"), ("m", "z"), routes={"a": lambda state: "m"})


@cases.case(
    "a router inside a branch decides for its branch only",
    rule="each token has its own state and its own way on",
    state={"x": 1, "log": [IN]},
    final={"log": [IN, "a", "c", "z"]},
    ran={"a": 1, "b": 1, "c": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a"), S(p, "b", log=False), S(p, "c"), S(p, "d"), merge("m"), join("j"), S(p, "z")]
    edges = [("f", "a"), ("f", "b"), ("a", "c"), ("a", "d"), ("c", "m"), ("d", "m"), ("m", "j"), ("b", "j"), ("j", "z")]
    return act(nodes, *edges, entries=("f",), routes={"a": lambda state: "c" if state["x"] == 1 else "d"})
