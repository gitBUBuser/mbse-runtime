# SPDX-License-Identifier: Apache-2.0
"""Failures: categories, clauses (which catches what, in which order), retries, the error dict, handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from contracts.case import Group
from contracts.support import Probe, S, SlowTimeout, act, fork, join, merge
from mbse_runtime.graph import END, Activity, Catch, Retry

cases = Group("failures")
IN = "in"


def err(step: str, message: str, kind: str = "python", attempts: int = 1) -> dict[str, Any]:
    return {"type": kind, "message": message, "step": step, "attempts": attempts}


ANY = (Catch(("any",), "h"),)


@cases.case(
    "a caught failure writes the error dict and goes on at the handler, not along the step's own edge",
    rule="the first matching clause writes the error dict and moves the token to its goto; the step's edge does not fire",
    final={"log": [IN, "h"], "error": err("a", "a failed")},
    ran={"h": 1},
    events=[
        {"type": "node_finished", "node": "a", "error": "a failed", "next": ["h"]},
        {"type": "error_caught", "node": "a", "error_type": "ValueError", "attempts": 1, "goto": ["h"], "key": "error"},
        {"type": "node_started", "node": "h"},
    ],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError, catch=ANY), S(p, "h"), S(p, "after")], ("a", "after"))


@cases.case(
    "a handler's writes come in the order of the branch the failed step was on",
    rule="record order is the scope tree's, so the handler sits where the failed step sat, not where it ended",
    final={"log": [IN, "a", "h", "z", "z2"], "error": err("m", "m failed")},
    ran={"a": 1, "h": 1, "z": 1, "z2": 1},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a"), S(p, "m", fail=ValueError, catch=ANY), S(p, "z", delay=0.02), S(p, "z2"), S(p, "h")]
    return act(nodes, ("z", "z2"), entries=("a", "m", "z"))


@cases.case(
    "a failure nobody catches fails the run",
    rule="no clause: the run fails with the step's own exception",
    error=ValueError,
    message="a failed",
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError)])


@cases.case(
    "a clause for another category does not catch",
    rule="clauses name a category or a class; python is not llm",
    error=ValueError,
    message="a failed",
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError, catch=(Catch(("llm",), "h"),)), S(p, "h")])


def _catching(types: tuple[str, ...], fail: type[BaseException] = ValueError, kind: str = "python") -> Callable[[Probe], Activity]:
    def build(p: Probe) -> Activity:
        return act([S(p, "a", fail=fail, kind=kind, catch=(Catch(types, "h"),)), S(p, "h")])

    return build


for types in (("python",), ("ValueError",), ("builtins.ValueError",), ("x.ValueError",), ("Exception",), ("tool", "any")):
    cases.case(
        f"a clause naming {types} catches a ValueError of a python step",
        rule="failures.catches: any, the failure's category, or a class name of its MRO (a dotted name also by its last part)",
        final={"log": [IN, "h"], "error": err("a", "a failed")},
        ran={"h": 1},
    )(_catching(types))

for types in (("tool",), ("KeyError",), ("ValueErr",), ("timeout",)):
    cases.case(
        f"a clause naming {types} does not catch a ValueError of a python step",
        rule="failures.catches: a name that is neither the category nor a class of the failure catches nothing",
        error=ValueError,
        message="a failed",
    )(_catching(types))

for cls in (TimeoutError, SlowTimeout):
    cases.case(
        f"{cls.__name__} is a timeout",
        rule="failures.category: a TimeoutError, or a class with Timeout in a name, is the category timeout",
        final={"error": err("a", "a failed", "timeout")},
        ran={"h": 1},
    )(_catching(("timeout",), fail=cls))

for kind in ("llm", "tool"):
    cases.case(
        f"a plain failure takes its step's kind ({kind})",
        rule="failures.category: an untagged failure is classed as the step's own kind",
        final={"error": err("a", "a failed", kind)},
    )(_catching(("any",), kind=kind))


@cases.case(
    "clauses are tried in order and the first match wins",
    rule="the export lists a step's own exception flows first, then its try regions",
    final={"log": [IN, "q"], "error": err("a", "a failed")},
    ran={"q": 1},
)
def _(p: Probe) -> Activity:
    clauses = (Catch(("llm",), "p"), Catch(("python",), "q"), Catch(("any",), "p"))
    return act([S(p, "a", fail=ValueError, catch=clauses), S(p, "p"), S(p, "q")])


@cases.case(
    "a handler may be a fork, and an append key gets the error as one item",
    rule="a handler reached by a clause is a node like any; failures.error_info goes through the key's reducer",
    final={"errors": [err("a", "a failed")], "log": [IN, "p", "q"]},
    ran={"p": 1, "q": 1},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a", fail=ValueError, catch=(Catch(("any",), "f", key="errors"),)), fork("f"), S(p, "p"), S(p, "q")]
    return act(nodes, ("f", "p"), ("f", "q"))


@cases.case(
    "a clause to END without a key stores nothing and ends the flow",
    rule="a clause whose key is None stores nothing; END ends the token",
    final={"error": {}, "log": [IN]},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError, catch=(Catch(("any",), END, key=None),))])


@cases.case(
    "a handler that is a merge takes each failed flow on",
    rule="a handler reached two ways needs a merge; each flow continues with its own error",
    final={"errors": [err("a", "a failed"), err("b", "b failed")], "log": [IN, "h", "h"]},
    ran={"h": 2},
)
def _(p: Probe) -> Activity:
    catch = (Catch(("any",), "m", key="errors"),)
    nodes = [S(p, "a", fail=ValueError, catch=catch), S(p, "b", fail=ValueError, catch=catch, delay=0.02), merge("m"), S(p, "h")]
    return act(nodes, ("m", "h"), entries=("a", "b"))


@cases.case(
    "the error dict: type, message, the step's title and the attempts used",
    rule="failures.error_info: the type is the category, step the model's title, attempts the tries of the catching step",
    final={"error": err("Step A", "a failed", "llm", 3)},
    ran={"h": 1},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a", title="Step A", kind="llm", fail=ValueError, retry=Retry(3, 0.0, 1.0), catch=ANY), S(p, "h")]
    return act(nodes)


@cases.case(
    "a retry that works writes once and leaves no error",
    rule="a step is tried up to `attempts` times; only the successful try's update is applied",
    final={"log": [IN, "a"], "error": {}},
    ran={"a": 1},
    events=[
        {"type": "step_retrying", "node": "a", "attempt": 1, "attempts": 3, "error_type": "ValueError"},
        {"type": "step_retrying", "node": "a", "attempt": 2, "attempts": 3, "error_type": "ValueError"},
        {"type": "node_finished", "node": "a", "error": None},
    ],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", fail=ValueError, times=2, retry=Retry(3, 0.0, 1.0))])


@cases.case(
    "a failure after the last attempt goes to its clause with the attempts counted",
    rule="retries first, then the first matching clause; error_caught carries the attempts",
    final={"log": [IN, "h"], "error": err("Step A", "a failed", "python", 3)},
    ran={"h": 1},
    events=[
        {"type": "step_retrying", "attempt": 1},
        {"type": "step_retrying", "attempt": 2},
        {"type": "error_caught", "node": "a", "attempts": 3, "goto": ["h"]},
    ],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", title="Step A", fail=ValueError, retry=Retry(3, 0.0, 1.0), catch=ANY), S(p, "h")])


@cases.case(
    "only the types a retry names are retried",
    rule="Retry.on: a timeout is not retried by a python-only retry; it goes to its clause at once",
    final={"error": err("a", "a failed", "timeout", 1)},
    ran={"h": 1},
    events=[{"type": "error_caught", "attempts": 1}],
)
def _(p: Probe) -> Activity:
    retry = Retry(3, 0.0, 1.0, ("python",))
    return act([S(p, "a", fail=TimeoutError, retry=retry, catch=ANY), S(p, "h")])


@cases.case(
    "a failed step does not arrive at its join, which then never fires",
    rule="the token left by the clause; the join's queue stays short and the run ends with a warning",
    final={"log": [IN, "h", "b"], "error": err("a", "a failed")},
    ran={"h": 1, "b": 1},
    events=[{"type": "log", "level": "warning", "message": "join 'j' never fired: 1 of 2 flows arrived"}],
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", fail=ValueError, catch=ANY), S(p, "b"), S(p, "h"), join("j"), S(p, "z")]
    return act(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "z"), entries=("f",))


@cases.case(
    "a failure nobody catches stops the other branches",
    rule="the run fails and every other task is cancelled; their writes are never made",
    error=ValueError,
    message="a failed",
    ran={},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", fail=ValueError), S(p, "b", delay=0.2), S(p, "c", delay=30)]
    return act(nodes, ("f", "a"), ("f", "b"), ("b", "c"), entries=("f",))
