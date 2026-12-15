# SPDX-License-Identifier: Apache-2.0
"""Read-only keys: an `in` parameter of an activity keeps the caller's input, and a step that writes it fails. A local
key's initial value (`Key.initial`, SysML `:=`): computed once from the bound arguments, refused where a run or a caller
gives the key its value."""

from __future__ import annotations

import asyncio
import importlib
import re
from collections.abc import Mapping
from typing import Any

import jsonschema
import pytest
from core_support import activity, keys, record, run, writes

from mbse_runtime import compose
from mbse_runtime import runner as runner_mod
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import ReadOnlyKeyError
from mbse_runtime.graph import Activity, Catch, Node
from mbse_runtime.ir.load import schema as ir_schema
from mbse_runtime.keys import Key

ir_load = importlib.import_module("mbse_runtime.ir.load")

TOPIC = Key("topic", "given", shared=False, read_only=True)


def test_a_key_is_writable_unless_it_says_otherwise():
    assert Key("x").read_only is False
    assert Key("topic", read_only=True).read_only is True


def test_the_loader_reads_read_only_and_defaults_to_false():
    rows = [
        {"name": "topic", "default": "", "reducer": "last", "window": 0, "per_run": False, "shared": False, "read_only": True},
        {"name": "other", "default": None, "reducer": "last", "window": 0, "per_run": False, "shared": False},
    ]
    table = ir_load._keys({"keys": rows})
    assert (table["topic"].read_only, table["other"].read_only) == (True, False)


def test_the_schema_accepts_a_boolean_and_nothing_else():
    row = {"name": "topic", "default": "", "reducer": "last", "window": 0, "per_run": False, "shared": False}
    key = {"$ref": "#/$defs/Key", "$defs": ir_schema()["$defs"]}
    jsonschema.validate({**row, "read_only": True}, key)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**row, "read_only": "yes"}, key)


def test_a_step_that_writes_an_in_parameter_fails_and_the_value_stays():
    act = activity([writes("Creativity agent", topic="changed")], entries=("Creativity agent",), keys=keys(TOPIC))
    with pytest.raises(ReadOnlyKeyError) as caught:
        run(act, {"topic": "given"})
    assert str(caught.value) == (
        "step 'Creativity agent' wrote 'topic', an in parameter of the activity: in parameters are read-only. "
        "Assign it to a new local and write that."
    )


def test_a_step_that_writes_other_keys_keeps_the_in_parameter():
    final = run(activity([writes("a", x=3)], keys=keys(TOPIC)), {"topic": "given"})
    assert (final["topic"], final["x"]) == ("given", 3)


def test_the_failure_is_the_steps_own_so_its_clause_can_catch_it():
    handled = []
    clause = (Catch(("any",), "h"),)
    act = activity([Node("a", lambda state: {"topic": "x"}, catch=clause), Node("h", lambda state: handled.append(1))], keys=keys(TOPIC))
    final = run(act, {"topic": "given"})
    assert handled == [1] and final["topic"] == "given"


def test_a_caught_error_is_never_stored_in_an_in_parameter():
    def fail(state):
        raise ValueError("boom")

    clause = (Catch(("any",), "h", "topic"),)
    act = activity([Node("a", fail, catch=clause), writes("h")], keys=keys(TOPIC))
    with pytest.raises(ReadOnlyKeyError, match="'topic'"):
        run(act, {"topic": "given"})


def test_a_triggers_payload_sets_an_in_parameter():
    seen = []
    act = activity([Node("a", lambda state: seen.append(state["topic"]))], keys=keys(TOPIC))
    asyncio.run(runner_mod.ActivityRunner(current(), "Main", act).run({"topic": "payload"}))
    assert seen == ["payload"]


def test_a_calls_arguments_set_the_callees_in_parameter():
    seen = []
    inner_keys = keys(Key("topic", "", shared=False, read_only=True))
    inner = Activity("Inner", inner_keys, [Node("i", lambda state: seen.append(state["topic"]))], entries=("i",))

    async def call(state):
        await compose.call(inner, state, args={"topic": "from the caller"})

    run(activity([Node("a", call)]))
    assert seen == ["from the caller"]


def test_a_failed_write_is_not_in_the_state_events():
    events = record("state")
    with pytest.raises(ReadOnlyKeyError):
        run(activity([writes("a", topic="changed")], keys=keys(TOPIC)), {"topic": "given"})
    assert all("topic" not in (event.get("keys") or {}) for event in events)


# --- a local key's initial value -------------------------------------------------------------------------------------


def test_a_keys_initial_value_is_computed_once_after_the_arguments_and_sends_no_event_of_its_own():
    seen: list[dict[str, Any]] = []

    def opening(state: Mapping[str, Any]) -> list[str]:
        seen.append(dict(state))
        return [f"About {state['topic']}"]

    inner_keys = keys(TOPIC, Key("messages", None, reducer="append", shared=False, initial=opening))
    inner = Activity("Inner", inner_keys, [writes("i", messages=["more"])], entries=("i",))
    finals: list[dict[str, Any]] = []

    async def call(state: dict[str, Any]) -> None:
        finals.append((await compose.call(inner, state, args={"topic": "from the caller"}))[1])

    events = record("state")
    run(activity([Node("a", call)]))
    assert [given["topic"] for given in seen] == ["from the caller"]  # once, with the argument bound
    assert finals[0]["messages"] == ["About from the caller", "more"]
    assert [sorted(event["values"]) for event in events if event["activity"] == "Inner"] == [["log", "messages"]]  # the step's


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ({"default": []}, "Main: key opening has a default and an initial value: give it one start value (its default is null)"),
        ({"shared": True}, "Main: key opening: only a local key has an initial value (it is shared)"),
        ({"read_only": True}, "Main: key opening: only a local key has an initial value (it is read_only)"),
    ],
)
def test_the_loader_refuses_an_initial_value_beside_a_default_or_on_a_shared_or_read_only_key(row: dict[str, Any], problem: str):
    key = {"name": "opening", "default": None, "reducer": "last", "window": 0, "per_run": False, "shared": False}
    with pytest.raises(ir_load.IrError, match=re.escape(problem)):
        ir_load._keys({"name": "Main", "keys": [{**key, "initial": {"kind": "lit", "value": ["hi"]}, **row}]})


def test_the_loader_refuses_a_trigger_whose_payload_goes_to_a_key_with_an_initial_value():
    key = {"name": "opening", "default": None, "reducer": "last", "window": 0, "per_run": False, "shared": False}
    act = {
        "name": "Main",
        "keys": [{**key, "initial": {"kind": "lit", "value": ["hi"]}}],
        "nodes": [],
        "edges": [],
        "regions": [],
        "triggers": [{"kind": "signal", "id": "t1", "label": "On go", "payload_key": "opening", "entry": "a", "signal": "go"}],
    }
    with pytest.raises(ir_load.IrError, match="Main: trigger On go writes its payload to 'opening', which starts at its initial value"):
        ir_load._check_keys(act, ir_load._keys(act))
