# SPDX-License-Identifier: Apache-2.0
"""Building blocks of the contract cases: the key table, steps that count how often they ran, control nodes, activities."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from mbse_runtime.graph import Activity, Control, Node
from mbse_runtime.keys import Key, table


class SlowTimeout(Exception):
    """A timeout by its class name only (a failure category `timeout` is also read from "Timeout" in a class name)."""


def key_table(*more: Key) -> dict[str, Key]:
    """The keys the cases share: plain x, y, n, an append log (and a window of two), merge visits, a plain error dict, an
    append list of errors."""
    return table(
        [
            Key("x", 0),
            Key("y", 0),
            Key("n", 0),
            Key("log", [], reducer="append"),
            Key("last_two", [], reducer="append", window=2),
            Key("visits", {}, reducer="merge"),
            Key("error", {}),
            Key("errors", [], reducer="append"),
            *more,
        ]
    )


KEYS = key_table()
START: dict[str, Any] = {"log": ["in"], "last_two": [1, 2, 3]}  # last_two [2, 3] once the window applies


class Probe:
    """What the steps of one case did: bodies completed (`ran`), attempts begun (`tries`), routes evaluated (`routed`)."""

    def __init__(self) -> None:
        self.ran: Counter[str] = Counter()
        self.tries: Counter[str] = Counter()
        self.routed: Counter[str] = Counter()
        self.seen: dict[str, Any] = {}  # whatever a step wants to tell the case's expectation


def S(
    p: Probe,
    name: str,
    *,
    write: dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    fail: type[BaseException] | None = None,
    times: int | None = None,
    delay: float = 0.0,
    sync: bool = False,
    log: bool = True,
    **options: Any,
) -> Node:
    """A step. It logs its name (log=False: not), writes `write` (a dict, or a function of the state it saw), and counts
    itself in `p.ran` when its body completes. fail: raises that class (message "<name> failed") on its first `times`
    attempts (None: every attempt). delay: model seconds it takes (a sync step blocks its thread)."""

    def finish(state: dict[str, Any]) -> dict[str, Any]:
        p.tries[name] += 1
        if fail is not None and (times is None or p.tries[name] <= times):
            raise fail(f"{name} failed")
        update: dict[str, Any] = {"log": [name]} if log else {}
        update.update(write(state) if callable(write) else (write or {}))
        p.ran[name] += 1
        return update

    if sync:

        def run_sync(state: dict[str, Any]) -> dict[str, Any]:
            if delay:
                time.sleep(delay)
            return finish(state)

        return Node(name, run_sync, **options)

    async def run(state: dict[str, Any]) -> dict[str, Any]:
        if delay:
            await asyncio.sleep(delay)
        return finish(state)

    return Node(name, run, **options)


def fork(name: str) -> Control:
    return Control(name, "fork")


def join(name: str, title: str = "") -> Control:
    return Control(name, "join", title=title)


def merge(name: str) -> Control:
    return Control(name, "merge")


def flow_final(name: str) -> Control:
    return Control(name, "flow_final")


def activity_final(name: str) -> Control:
    return Control(name, "activity_final")


def act(
    nodes: list[Any], *edges: tuple[str, str], entries: tuple[str, ...] = ("a",), name: str = "A", keys: Any = None, **options: Any
) -> Activity:
    return Activity(name, KEYS if keys is None else keys, nodes, edges=list(edges), entries=entries, **options)
