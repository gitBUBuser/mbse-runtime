# SPDX-License-Identifier: Apache-2.0
"""State: keys and reducers, parallel writes, what a step may write, and what a branch sees."""

from __future__ import annotations

from contracts.case import Group
from contracts.support import Probe, S, act, fork, join, key_table
from mbse_runtime.errors import ParallelWriteError, ReadOnlyKeyError
from mbse_runtime.graph import Activity, Node
from mbse_runtime.keys import Key

cases = Group("state")
IN = "in"
CONFLICT = (
    "'{a}' and '{b}' both wrote 'x' in parallel branches. Give the key a reducer (append or merge), or let one step run after the other."
)


def two_branches(p: Probe, a: Node, b: Node) -> Activity:
    return act(
        [fork("f"), a, b, join("j"), S(p, "z")], ("f", a.name), ("f", b.name), (a.name, "j"), (b.name, "j"), ("j", "z"), entries=("f",)
    )


@cases.case(
    "two branches writing one plain key conflict",
    rule="a plain key written by two parallel branches raises ParallelWriteError at the join",
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
    ran={"a": 1, "b": 1},
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}), S(p, "b", write={"x": 2}))


@cases.case(
    "equal values conflict too",
    rule="conflicts come from the set of written keys, not from comparing values",
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}), S(p, "b", write={"x": 1}))


@cases.case(
    "a branch writing a key's old value still conflicts",
    rule="branch A writing x = 1 (its old value) and branch B writing x = 2 conflict",
    state={"x": 1},
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}), S(p, "b", write={"x": 2}))


@cases.case(
    "the conflict does not depend on which branch is slow (first slow)",
    rule="deterministic whatever the timing",
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}, delay=0.03), S(p, "b", write={"x": 2}))


@cases.case(
    "the conflict does not depend on which branch is slow (second slow)",
    rule="deterministic whatever the timing",
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}), S(p, "b", write={"x": 2}, delay=0.03))


@cases.case(
    "a conflict names the steps by their titles",
    rule="the message names the first conflicting pair in record order, by the steps' names in the model",
    error=ParallelWriteError,
    message=CONFLICT.format(a="First", b="Second"),
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}, title="First"), S(p, "b", write={"x": 2}, title="Second"))


@cases.case(
    "a conflict stays a failure of the run: a clause of the writing step does not catch it",
    rule="raised by the join, so no clause of the activity sees it",
    error=ParallelWriteError,
)
def _(p: Probe) -> Activity:
    from mbse_runtime.graph import END, Catch

    catch = (Catch(("any",), END),)
    return two_branches(p, S(p, "a", write={"x": 1}, catch=catch), S(p, "b", write={"x": 2}, catch=catch))


@cases.case(
    "two entries writing one plain key conflict",
    rule="entries act as a virtual fork",
    error=ParallelWriteError,
    message=CONFLICT.format(a="a", b="b"),
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"x": 1}), S(p, "b", write={"x": 1})], entries=("a", "b"))


@cases.case(
    "a write before the fork and one in a branch are not parallel",
    rule="two records are parallel only when they sit in different branches of one fork",
    final={"x": 2},
    ran={"a": 1, "b": 1, "c": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    nodes = [S(p, "a", write={"x": 1}), fork("f"), S(p, "b", write={"x": 2}), S(p, "c"), join("j"), S(p, "z")]
    return act(nodes, ("a", "f"), ("f", "b"), ("f", "c"), ("b", "j"), ("c", "j"), ("j", "z"))


@cases.case(
    "a write after the join may overwrite what the branches wrote",
    rule="after a join the flow is one again; its writes come after both branches'",
    final={"x": 9},
    ran={"a": 1, "b": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    nodes = [fork("f"), S(p, "a", write={"x": 1}), S(p, "b", write={"y": 1}), join("j"), S(p, "z", write={"x": 9})]
    return act(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "z"), entries=("f",))


@cases.case("a step after another may write the same plain key", rule="only parallel writes conflict", final={"x": 2}, ran={"a": 1, "b": 1})
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"x": 1}), S(p, "b", write={"x": 2})], ("a", "b"))


@cases.case(
    "conflicts reach across nested forks",
    rule="a write in one outer branch and a write deep in another are parallel",
    error=ParallelWriteError,
    message=CONFLICT.format(a="p", b="s"),
)
def _(p: Probe) -> Activity:
    nodes = [fork("f1"), fork("f2"), S(p, "p", write={"x": 1}), S(p, "q"), join("j2"), S(p, "s", write={"x": 2}), join("j1"), S(p, "t")]
    edges = [("f1", "f2"), ("f1", "s"), ("f2", "p"), ("f2", "q"), ("p", "j2"), ("q", "j2"), ("j2", "j1"), ("s", "j1"), ("j1", "t")]
    return act(nodes, *edges, entries=("f1",))


@cases.case(
    "merge keys merge in branch order",
    rule="later branches override earlier ones on a shared dict key, whichever ends first",
    final={"visits": {"k": "b", "a": 1, "b": 1}},
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"visits": {"k": "a", "a": 1}}, delay=0.03), S(p, "b", write={"visits": {"k": "b", "b": 1}}))


@cases.case(
    "a windowed append key keeps its newest items",
    rule="keys: an append key with a window keeps only its newest items (the input goes through the window too)",
    final={"last_two": [5, 6]},
    ran={"a": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"last_two": [4, 5, 6]})])


@cases.case(
    "a windowed key of two branches applies the window in branch order",
    rule="replay applies each write through the reducer, branch 0 first: [2,3] + [4] -> [3,4], then [5,6] -> [5,6]",
    final={"last_two": [5, 6]},
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"last_two": [4]}, delay=0.02), S(p, "b", write={"last_two": [5, 6]}))


@cases.case(
    "a windowed key that nothing writes keeps the input through its window",
    rule="keys: the input goes through each key's reducer",
    final={"last_two": [2, 3], "log": [IN]},
    ran={"a": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", log=False)])


@cases.case(
    "keys outside the activity are dropped from the input and from a step's update",
    rule="a step only ever sees and writes the activity's keys",
    state={"log": [IN], "zzz": 1},
    absent=("zzz", "nope"),
    final={"x": 0},
    ran={"a": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"nope": 1})])


@cases.case(
    "a step that only writes unknown keys writes nothing",
    rule="keys: unknown keys are ignored, so the step finished with no keys and no state event",
    final={"log": [IN, "b"]},
    ran={"a": 1, "b": 1},
    events=[{"type": "node_finished", "node": "a", "keys": []}, {"type": "node_finished", "node": "b", "keys": ["log"]}],
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", log=False, write={"nope": 1}), S(p, "b")], ("a", "b"))


@cases.case(
    "steps that write nothing leave the state as it was",
    rule="a step that returns nothing changes nothing",
    final={"log": [IN, "c"], "x": 0},
    ran={"a": 1, "b": 1, "c": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", log=False), S(p, "b", log=False), S(p, "c")], ("a", "b"), ("b", "c"))


@cases.case(
    "sync steps run in threads and join like async ones",
    rule="a sync step is a step; one slow step never holds the other back, and the order is the fork's",
    final={"log": [IN, "a", "b", "z"]},
    ran={"a": 1, "b": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", sync=True, delay=0.03), S(p, "b", sync=True))


@cases.case(
    "a branch sees its own writes only until the join",
    rule="each branch gets its own copy of the state at the fork",
    final={"x": 1, "y": 100},
    ran={"a": 1, "b": 1, "z": 1},
)
def _(p: Probe) -> Activity:
    return two_branches(p, S(p, "a", write={"x": 1}), S(p, "b", write=lambda state: {"y": 100 + state["x"] * 7}, delay=0.02))


READ_ONLY = key_table(Key("topic", "given", read_only=True))


@cases.case(
    "a step's write to a read-only key raises and is never dropped",
    rule="a read-only key (an in parameter) keeps the caller's input: a step that writes it fails with ReadOnlyKeyError",
    state={"topic": "given"},
    error=ReadOnlyKeyError,
    message="step 'a' wrote 'topic', an in parameter of the activity: in parameters are read-only. "
    "Assign it to a new local and write that.",
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"topic": "changed"})], keys=READ_ONLY)


@cases.case(
    "a read-only key is left as it was by steps that write other keys",
    rule="reading a read-only key is free; only writing it fails",
    state={"topic": "given"},
    final={"topic": "given", "x": 1},
    ran={"a": 1, "b": 1},
)
def _(p: Probe) -> Activity:
    return act([S(p, "a", write={"x": 1}), S(p, "b", write=lambda state: {"y": len(state["topic"])})], ("a", "b"), keys=READ_ONLY)
