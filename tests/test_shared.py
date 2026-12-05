# SPDX-License-Identifier: Apache-2.0
"""The shared primitives: keys and reducers, events, run resources - and the package's import rules."""

from __future__ import annotations

import asyncio
import pathlib
import re

from core_support import wire

import mbse_runtime
from mbse_runtime import context, events
from mbse_runtime.context import runtime as current
from mbse_runtime.keys import Key, apply_payload, apply_write, initial, table

SRC = pathlib.Path(mbse_runtime.__file__).resolve().parent


def test_no_langgraph_or_langchain_import_anywhere():
    pattern = re.compile(r"^\s*(from|import)\s+(langgraph|langchain\w*)\b", re.M)
    offenders = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_writes_go_through_the_key_reducers():
    keys = table(
        [
            Key("n", 0),
            Key("log", [], reducer="append", window=3),
            Key("seen", {}, reducer="merge"),
        ]
    )
    assert apply_write(keys["n"], 1, 2) == 2
    assert apply_write(keys["log"], [1, 2], [3, 4]) == [2, 3, 4]
    assert apply_write(keys["seen"], {"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert apply_write(None, "old", "new") == "new"


def test_a_payload_is_appended_as_one_item():
    log = Key("log", [], reducer="append", window=2)
    assert apply_payload(log, [1, 2], {"x": 3}) == [2, {"x": 3}]
    assert apply_payload(Key("seen", {}, reducer="merge"), {"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert apply_payload(Key("n", 0), 1, 5) == 5


def test_initial_values_are_fresh_copies():
    keys = table([Key("items", [], reducer="append")])
    first = initial(keys)
    first["items"].append(1)
    assert initial(keys) == {"items": []}


def test_events_reach_sinks_and_wires_and_never_stdout(capsys):
    seen = []
    remove = current().events.add_sink(seen.append)
    lines = wire()
    events.emit("node_started", activity="Main", node="n1")
    remove()
    events.emit("node_finished", activity="Main", node="n1", keys=[], error=None, duration=0.0)
    assert seen == [{"type": "node_started", "seq": 1, "run_path": "", "activity": "Main", "node": "n1"}]
    assert [(line["type"], line["seq"]) for line in lines] == [("node_started", 1), ("node_finished", 2)]
    assert capsys.readouterr().out == ""  # stdout is the user's: events never go there


def test_run_resources_close_in_reverse_order_and_survive_a_failing_closer():
    closed = []
    resources = context.RunResources()

    async def first():
        closed.append("first")

    async def broken():
        raise RuntimeError("boom")

    async def last():
        closed.append("last")

    for closer in (first, broken, last):
        resources.on_close(closer)
    asyncio.run(resources.aclose())
    assert closed == ["last", "first"]
    assert resources.closed
