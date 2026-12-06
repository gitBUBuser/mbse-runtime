# SPDX-License-Identifier: Apache-2.0
"""Random explicit series-parallel activities, and a sequential reference interpreter for them (the property tests).

A model is a tree: a sequence of items, each a step, a fork of 2-3 branches (a join closes it), a router diamond (a router
step, two arms, a merge) or a bounded loop (a counter step, a merge, the body, a router step back through the merge). It is
compiled to an `Activity` of explicit nodes. Steps write append, merge and disjoint plain keys: never one plain key in
two parallel branches (each step owns its plain key; each loop its counter).

The reference (`reference`) runs the same `Activity` SEQUENTIALLY on one state: a fork's branches one after another in
fork-edge order up to their join, a router's choice as chosen. The join law is exactly that: appends in branch order,
merges in branch order, disjoint plain keys just set. It counts the steps it ran (what a run needs to stay within its limit).
"""

from __future__ import annotations

import asyncio
import copy
import random
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from mbse_runtime import keys as keys_mod
from mbse_runtime import scheduler
from mbse_runtime.graph import END, Activity, Control, Node
from mbse_runtime.keys import Key, table

SHARED_KEY = "shared"  # the plain key two parallel branches fight over in the conflict property


async def _unset(state: dict[str, Any]) -> dict[str, Any]:
    raise AssertionError("a generated step runs only through `attach`")


@dataclass
class Built:
    activity: Activity
    keys: dict[str, Key]
    updates: dict[str, Callable[[dict[str, Any]], dict[str, Any]]]


class Generator:
    def __init__(self, seed: int, conflict: bool = False) -> None:
        self.rng = random.Random(seed)
        self.conflict = conflict
        self.count = 0
        self.nodes: list[Any] = []
        self.edges: list[tuple[str, str]] = []
        self.routes: dict[str, Callable[[dict[str, Any]], str]] = {}
        self.key_list = [Key("log", [], reducer="append"), Key("seen", {}, reducer="merge")]
        self.updates: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}

    def name(self, prefix: str) -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    # the model ---------------------------------------------------------------------------------------------------

    def sequence(self, depth: int, low: int = 1, high: int = 4) -> list[Any]:
        return [self.item(depth) for _ in range(self.rng.randint(low, high))]

    def item(self, depth: int) -> Any:
        roll = self.rng.random()
        if depth < 2 and roll < 0.18:
            return ("fork", [self.sequence(depth + 1, 1, 3) for _ in range(self.rng.randint(2, 3))])
        if depth < 3 and roll < 0.32:
            return ("diamond", self.sequence(depth + 1, 1, 2), self.sequence(depth + 1, 1, 2), self.rng.randint(0, 2))
        if depth < 2 and roll < 0.42:
            return ("loop", self.sequence(depth + 1, 1, 2), self.rng.randint(1, 3))
        return ("step",)

    # compiling ---------------------------------------------------------------------------------------------------

    def step(self, prefix: str = "s", **extra: Any) -> str:
        name = self.name(prefix)
        plain = f"p_{name}"
        self.key_list.append(Key(plain, 0))
        writes_plain = self.rng.random() < 0.5
        writes_seen = self.rng.random() < 0.5
        value = self.rng.randint(1, 9)

        def update(state: dict[str, Any], name: str = name, plain: str = plain) -> dict[str, Any]:
            out: dict[str, Any] = {"log": [name]}
            if writes_plain:
                out[plain] = value
            if writes_seen:
                out["seen"] = {name: value, "common": name}
            out.update(extra)
            return out

        self.updates[name] = update
        self.nodes.append(Node(name, _unset))  # the real function is attached per run (`attach`)
        return name

    def compile(self, items: list[Any]) -> tuple[str, str]:
        """Compiles a sequence and returns (its entry node, its exit node): the exit takes one edge out."""
        first = last = ""
        for item in items:
            entry, exit_ = self.compile_item(item)
            if last:
                self.edges.append((last, entry))
            else:
                first = entry
            last = exit_
        return first, last

    def compile_item(self, item: Any) -> tuple[str, str]:
        kind = item[0]
        if kind == "step":
            name = self.step()
            return name, name
        if kind == "fork":
            fork, closing = self.name("f"), self.name("j")
            self.nodes += [Control(fork, "fork"), Control(closing, "join")]
            for branch in item[1]:
                entry, exit_ = self.compile(branch)
                self.edges += [(fork, entry), (exit_, closing)]
            return fork, closing
        if kind == "diamond":
            router, merged = self.step("r"), self.name("m")
            counter = f"d_{router}"
            self.key_list.append(Key(counter, 0))
            plain = self.updates[router]
            self.updates[router] = lambda state, plain=plain, counter=counter: {**plain(state), counter: state[counter] + 1}
            self.nodes.append(Control(merged, "merge"))
            arms = []
            for arm in (item[1], item[2]):
                entry, exit_ = self.compile(arm)
                self.edges.append((exit_, merged))
                arms.append(entry)
            pick = item[3]
            self.edges += [(router, arm) for arm in arms]
            self.routes[router] = lambda state, arms=arms, pick=pick, counter=counter: arms[(pick + state[counter]) % 2]
            return router, merged
        counter = f"n_{self.name('c')}"
        self.key_list.append(Key(counter, 0))
        start = self.name("lp")
        self.updates[start] = lambda state, counter=counter: {"log": [start], counter: 0}
        self.nodes.append(Node(start, _unset))
        again, after = self.name("lm"), self.name("lx")
        self.nodes += [Control(again, "merge"), Control(after, "merge")]
        entry, exit_ = self.compile(item[1])
        back = self.name("lr")
        self.updates[back] = lambda state, counter=counter: {"log": [back], counter: state[counter] + 1}
        self.nodes.append(Node(back, _unset))
        self.edges += [(start, again), (again, entry), (exit_, back), (back, again), (back, after)]
        bound = item[2]
        self.routes[back] = lambda state, counter=counter, bound=bound: again if state[counter] < bound else after
        return start, after

    def build(self) -> Built:
        if self.conflict:
            items = [*self.sequence(0, 0, 2), ("conflict",), *self.sequence(0, 0, 2), ("step",)]
        else:
            items = [*self.sequence(0, 1, 4), ("step",)]  # a merge or join at the end needs a way out
        entry, _ = self.compile_conflicted(items)
        keys = table(self.key_list)
        activity = Activity("G", keys, self.nodes, edges=self.edges, routes=self.routes, entries=(entry,), max_steps=10_000)
        return Built(activity, keys, dict(self.updates))

    def compile_conflicted(self, items: list[Any]) -> tuple[str, str]:
        """Like `compile`, with ("conflict",): a fork whose first two branches both write the plain key `shared`."""
        if not any(item[0] == "conflict" for item in items):
            return self.compile(items)
        self.key_list.append(Key(SHARED_KEY, 0))
        fork, closing = self.name("f"), self.name("j")
        self.nodes += [Control(fork, "fork"), Control(closing, "join")]
        branches = []
        for _ in range(2):
            writer = self.step("w", **{SHARED_KEY: self.rng.choice([1, 1, 2])})
            before, after = self.sequence(1, 0, 1), self.sequence(1, 0, 1)
            branches.append([*before, ("named", writer), *after])
        entry_exit = []
        for branch in branches:
            entry, exit_ = self.compile_with_named(branch)
            self.edges += [(fork, entry), (exit_, closing)]
            entry_exit.append((entry, exit_))
        head = [item for item in items[: items.index(("conflict",))]]
        tail = [item for item in items[items.index(("conflict",)) + 1 :]]
        pieces: list[tuple[str, str]] = []
        if head:
            pieces.append(self.compile(head))
        pieces.append((fork, closing))
        if tail:
            pieces.append(self.compile(tail))
        for (_, exit_), (entry, _) in pairwise(pieces):
            self.edges.append((exit_, entry))
        return pieces[0][0], pieces[-1][1]

    def compile_with_named(self, items: list[Any]) -> tuple[str, str]:
        first = last = ""
        for item in items:
            entry, exit_ = (item[1], item[1]) if item[0] == "named" else self.compile_item(item)
            if last:
                self.edges.append((last, entry))
            else:
                first = entry
            last = exit_
        return first, last


def attach(built: Built, delay_of: Callable[[str], int], max_steps: int | None = None) -> Activity:
    """The activity with real step functions: each runs its pure update after `delay_of(name)` turns of the event loop."""

    def make(name: str) -> Callable[[dict[str, Any]], Any]:
        async def fn(state: dict[str, Any]) -> dict[str, Any]:
            for _ in range(delay_of(name)):  # the step's duration, in turns of the event loop
                await asyncio.sleep(0)
            return built.updates[name](state)

        return fn

    base = built.activity
    nodes = [Node(n.name, make(n.name)) if isinstance(n, Node) else n for n in base.nodes]
    return Activity(
        base.name,
        built.keys,
        nodes,
        edges=base.edges,
        routes=base.routes,
        entries=base.entries,
        max_steps=base.max_steps if max_steps is None else max_steps,
    )


def reference(built: Built, start: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The sequential reference run: (final state, steps run)."""
    act = built.activity
    state = scheduler.input_state(built.keys, start)
    steps = 0

    def write(update: dict[str, Any]) -> None:
        for name, value in update.items():
            state[name] = keys_mod.apply_write(built.keys.get(name), state.get(name), value)

    def go(name: str) -> str:
        """Follows the flow from `name` until it ends (END) or reaches a join (its name, not run)."""
        nonlocal steps
        while name != END:
            node = act.by_name[name]
            if isinstance(node, Node):
                steps += 1
                write(built.updates[name](copy.deepcopy(state)))
                route = act.routes.get(name)
                targets = act.out.get(name, ())
                name = route(copy.deepcopy(state)) if route else (targets[0] if targets else END)
            elif node.kind == "fork":
                joins = {go(target) for target in act.out[name]}
                if len(joins) != 1:
                    raise ValueError(f"expected one join, got {joins!r}")
                name = joins.pop()
                if name == END:
                    return END
                name = act.out[name][0]  # past the join
            elif node.kind == "join":
                return name
            else:  # merge
                name = act.out[name][0]
        return END

    go(act.entries[0])
    return state, steps
