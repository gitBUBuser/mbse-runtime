# SPDX-License-Identifier: Apache-2.0
"""An activity description with an implicit fork, merge, join or decision is refused when it is built, naming the node."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from contracts.support import Probe, S, act, activity_final, flow_final, fork, join, merge
from mbse_runtime.graph import END, Activity, Catch


@dataclass(frozen=True)
class Refused:
    id: str
    rule: str
    build: Callable[[Probe], Activity]
    message: str  # a regular expression


def _two(p: Probe, *nodes: Any) -> list[Any]:
    return [S(p, "a"), S(p, "b"), S(p, "c"), *nodes]


REFUSED = [
    Refused(
        "a step with two outgoing edges",
        "use a fork to run several flows or a router to choose one",
        lambda p: act(_two(p), ("a", "b"), ("a", "c")),
        "step 'a' has 2 outgoing edges",
    ),
    Refused(
        "a step with two incoming flows",
        "a merge or a join goes in front of it",
        lambda p: act(_two(p), ("a", "c"), ("b", "c")),
        "step 'c' has 2 incoming flows",
    ),
    Refused(
        "a handler reached by an edge and a clause",
        "a clause is an incoming flow too",
        lambda p: act([S(p, "a", catch=(Catch(("any",), "h"),)), S(p, "b"), S(p, "h")], ("b", "h")),
        "step 'h' has 2 incoming flows",
    ),
    Refused(
        "a merge with two outgoing edges",
        "a merge has exactly one way out",
        lambda p: act([*_two(p), merge("m")], ("a", "m"), ("m", "b"), ("m", "c")),
        "merge 'm' has 2 outgoing edges",
    ),
    Refused(
        "a join with two outgoing edges",
        "a join has exactly one way out",
        lambda p: act([*_two(p), join("j")], ("a", "j"), ("j", "b"), ("j", "c")),
        "join 'j' has 2 outgoing edges",
    ),
    Refused(
        "a join with no incoming edge",
        "a join waits for at least one flow",
        lambda p: act([join("j"), S(p, "a")], ("j", "a")),
        "join 'j' has no incoming edge",
    ),
    Refused(
        "a fork with no way out",
        "a fork starts at least one flow",
        lambda p: act([fork("f")], entries=("f",)),
        "fork 'f' has no outgoing edge",
    ),
    Refused(
        "a fork with two incoming flows",
        "a merge goes in front of it",
        lambda p: act([*_two(p), fork("f")], ("a", "f"), ("b", "f"), ("f", "c")),
        "fork 'f' has 2 incoming flows",
    ),
    Refused(
        "a flow final with a way out",
        "nothing continues after a final",
        lambda p: act([flow_final("x"), S(p, "a")], ("x", "a")),
        "flow final 'x' has an outgoing edge",
    ),
    Refused(
        "an activity final with a way out",
        "nothing continues after a final",
        lambda p: act([activity_final("x"), S(p, "a")], ("x", "a")),
        "activity final 'x' has an outgoing edge",
    ),
    Refused(
        "an edge from a tuple of sources",
        "there are no implicit joins; use a join node",
        lambda p: act([S(p, "a"), S(p, "b")], cast(Any, (("a", "b"), "b"))),
        "a source is one node name",
    ),
    Refused(
        "an entry that is not a node",
        "an entry names a step or a control node",
        lambda p: act([S(p, "a")], entries=("zzz",)),
        "entry names 'zzz'",
    ),
    Refused(
        "a route on a control node",
        "only a step has a route",
        lambda p: act([S(p, "a"), join("j")], ("a", "j"), routes={"j": lambda s: "a"}),
        "not a step",
    ),
    Refused("two nodes with one name", "names are unique", lambda p: act([S(p, "a"), S(p, "a")]), "two nodes are named 'a'"),
    Refused("an edge to nowhere", "edges name nodes", lambda p: act([S(p, "a")], ("a", "zzz")), "an edge names 'zzz'"),
]

ALLOWED = {
    "several clauses of one step to one handler count once": lambda p: act(
        [S(p, "a", catch=(Catch(("llm",), "h"), Catch(("any",), "h"))), S(p, "h")]
    ),
    "a merge takes several flows": lambda p: act(_two(p, merge("m")), ("a", "m"), ("b", "m"), ("m", "c"), entries=("a", "b")),
    "a final takes several flows": lambda p: act([S(p, "a"), S(p, "b"), flow_final("x")], ("a", "x"), ("b", "x"), entries=("a", "b")),
    "a router with two edges and a route": lambda p: act(_two(p), ("a", "b"), ("a", "c"), routes={"a": lambda s: "b"}),
    "an edge to END": lambda p: act([S(p, "a")], ("a", END)),
}
