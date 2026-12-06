# SPDX-License-Identifier: Apache-2.0
"""Small helpers for the runtime-core tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Generator
from importlib import resources
from itertools import pairwise
from typing import Any

import jsonschema

from mbse_runtime import cli, context, ide, scheduler
from mbse_runtime.graph import Activity, Control, Node
from mbse_runtime.keys import Key, table
from mbse_runtime.program import Manifest

EVENTS_SCHEMA = json.loads((resources.files("mbse_runtime") / "protocol" / "events.schema.json").read_text(encoding="utf-8"))
_EVENTS = jsonschema.Draft202012Validator(EVENTS_SCHEMA)


def undescribed(event: dict[str, Any]) -> list[str]:
    """What is wrong with `event` as the wire carries it, by `protocol/events.schema.json`; [] for an event it describes,
    or one whose values were cut down (over the message limit)."""
    line, cut = ide.encode(event)
    if cut:
        return []
    return [
        f"event {event.get('seq')} ({event.get('type')}) {error.json_path}: {error.message}"
        for error in _EVENTS.iter_errors(json.loads(line))
    ]


def keys(*more: Key) -> dict[str, Key]:
    return table(
        [
            Key("x", 0),
            Key("y", 0),
            Key("log", [], reducer="append"),
            Key("seen", {}, reducer="merge"),
            Key("error", {}),
            *more,
        ]
    )


def writes(name: str, **update: Any) -> Node:
    """A step that logs its name (and writes `update`)."""

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [name], **update}

    return Node(name, step)


def fails(error: BaseException) -> Any:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        raise error

    return step


def control(name: str, kind: str) -> Control:
    """A control node (fork, join, merge, flow_final, activity_final) named `name`."""
    return Control(name, kind)


def activity(nodes: list[Node | Control], *edges: Any, entries: tuple[str, ...] = ("a",), **options: Any) -> Activity:
    return Activity("Main", options.pop("keys", keys()), nodes, edges=list(edges), entries=entries, **options)


def chain(length: int, **options: Any) -> Activity:
    names = [f"s{i:03}" for i in range(1, length + 1)]
    return activity([writes(name) for name in names], *pairwise(names), entries=(names[0],), **options)


def run(act: Activity, state: dict[str, Any] | None = None, **options: Any) -> dict[str, Any]:
    """One run of `act` on the test's runtime."""
    return asyncio.run(scheduler.run_activity(context.runtime(), act, state or {}, **options))


def record(*kinds: str) -> list[dict[str, Any]]:
    """The events the test's runtime emits from now on (each test has a runtime of its own)."""
    seen: list[dict[str, Any]] = []
    context.runtime().events.add_sink(lambda event: seen.append(event) if not kinds or event["type"] in kinds else None)
    return seen


class _Wire:
    def __init__(self, seen: list[dict[str, Any]], kinds: tuple[str, ...]) -> None:
        self.seen = seen
        self.kinds = kinds

    def put(self, line: str, essential: bool = False) -> bool:
        event = json.loads(line)
        if not self.kinds or event["type"] in self.kinds:
            self.seen.append(event)
        return True


def wire(*kinds: str) -> list[dict[str, Any]]:
    """What goes over the test runtime's wires from now on (the IDE channel, the events file), decoded again."""
    seen: list[dict[str, Any]] = []
    context.runtime().events.add_wire(_Wire(seen, kinds))
    return seen


def without_order(event: dict[str, Any]) -> dict[str, Any]:
    """An event without its sequence number (to compare it whole)."""
    return {name: value for name, value in event.items() if name != "seq"}


IDE = "127.0.0.1:9"  # MBSE_IDE for an IDE run whose channel a test does not open


@contextlib.contextmanager
def logging_restored() -> Generator[None]:
    """For tests that set up the process's logging (`cli.run`, `logs.setup`): the "mbse_runtime" logger as it was."""
    logger = logging.getLogger("mbse_runtime")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        yield
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def main_with(monkeypatch: Any, run_runtime: Any, **options: Any) -> None:
    """`cli.run` on the test's runtime, with the coroutine `run_runtime()` standing in for the program (its logging
    set-up undone afterwards)."""
    rt = context.runtime()
    monkeypatch.setattr(rt, "run_program", lambda manifest: run_runtime())
    with logging_restored():
        cli.run(rt, Manifest("t", (), **options))
