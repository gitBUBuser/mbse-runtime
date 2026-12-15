# SPDX-License-Identifier: Apache-2.0
"""Type checks at a «callActivity» boundary (`typecheck`, `handlers/call.py`): the arguments a call passes and the
results it takes back, against the types the called activity declares for its keys."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
from test_ir_compose import activity_of, assign, call_node, key_rows, load_model, model_of

from mbse_runtime import Runtime, RuntimeConfig, scheduler, typecheck
from mbse_runtime.errors import CallTypeError
from mbse_runtime.keys import Key, table


def lit(value: Any) -> dict[str, Any]:
    return {"kind": "lit", "value": value}


def run(argument: Any, declared: str | None, *, result: Any = "ok", result_type: str | None = "str", mode: str | None = None):
    """Main calls Helper(n=argument) -> got; Helper's `n` is typed `declared`, its `out` `result_type` and is assigned `result`."""
    rows = key_rows(table([Key("n", 0, shared=False), Key("out", "", shared=False)]))
    for row, declared_type in zip(rows, (declared, result_type), strict=True):
        if declared_type is not None:
            row["type"] = declared_type
    helper = activity_of("act_helper", "Helper", table([]), [assign("h1", "set_out", [("out", lit(result))])], start=False)
    helper["keys"] = rows
    main = activity_of(
        "act_main",
        "Main",
        table([Key("got", "", shared=False)]),
        [call_node("c1", "ask", "Ask", "act_helper", args=[("n", lit(argument))], results=[("got", "out")])],
    )
    manifest = load_model(model_of(main, helper))
    environ = {**os.environ, **({"MBSE_CHECK_CALL_TYPES": mode} if mode else {})}
    rt = Runtime(RuntimeConfig(environ=environ))
    events: list[dict[str, Any]] = []
    rt.events.add_sink(events.append)
    plan = next(p for p in manifest.activities if p.name == "Main")
    with rt.activate():
        final = asyncio.run(scheduler.run_activity(rt, plan.description(), {}))
    return final, events


def test_matching_values_pass():
    assert run(3, "int")[0]["got"] == "ok"


def test_an_argument_mismatch_names_the_step_the_parameter_and_both_types():
    with pytest.raises(CallTypeError) as caught:
        run("abc", "int")
    text = str(caught.value)
    assert "'Ask'" in text and "argument 'n'" in text and "'Helper'" in text and "expects int, got str 'abc'" in text
    assert getattr(CallTypeError, "mbse_category", "") == "python"


def test_a_result_mismatch_names_the_parameter_and_the_key_it_goes_to():
    with pytest.raises(CallTypeError, match=r"result 'out' of «activity» 'Helper' \(written to key 'got'\) expects str, got int 5"):
        run(3, "int", result=5)


def test_untyped_and_any_keys_are_never_checked():
    assert run("abc", None)[0]["got"] == "ok"
    assert run("abc", "Any", result=5, result_type="Any")[0]["got"] == 5


@pytest.mark.parametrize(
    ("declared", "value", "fits"),
    [
        ("int", True, False),
        ("int", 3.0, True),
        ("int", 3.5, False),
        ("float", 2, True),
        ("float", False, False),
        ("str | None", None, True),
        ("str", None, False),
        ("list[int]", [1, 2], True),
        ("list[int]", [1, "x"], False),
        ("dict[str, float]", {"a": 1.5}, True),
        ("dict", {}, True),
        ("markdown", "# t", True),
        ("Unknown", 5, True),
    ],
)
def test_the_rules_of_each_type(declared: str, value: object, fits: bool):
    check = typecheck.compile_type(declared)
    assert check is None or (check(value) is None) == fits


def test_a_nested_mismatch_names_the_item():
    check = typecheck.compile_type("list[int]")
    assert check is not None and check([1, "x"]) == "expects list[int], got str 'x' at [1]"


def test_a_named_type_is_a_dict_and_an_undefined_name_is_unchecked():
    check = typecheck.compile_type("Packet", ["Packet"])
    assert check is not None and check("x") is not None and check({}) is None
    assert typecheck.compile_type("Packet") is None


def test_warn_mode_goes_on_and_logs_and_off_checks_nothing():
    final, events = run("abc", "int", mode="warn")
    assert final["got"] == "ok"
    assert any(e["type"] == "log" and e["level"] == "warning" and "argument 'n'" in e["message"] for e in events)
    final, events = run("abc", "int", mode="off")
    assert final["got"] == "ok" and not any(e["type"] == "log" for e in events)


@pytest.mark.parametrize("declared", [None, "", "  "])
@pytest.mark.parametrize("value", [123, {"a": [1]}, None])
def test_a_key_with_no_type_accepts_any_value_as_argument_and_result(declared: str | None, value: object):
    assert typecheck.compile_type(declared) is None
    assert run(value, declared, result=value, result_type=declared)[0]["got"] == value


@pytest.mark.parametrize("declared", ["list[]", "dict[str, ]", "list[ ]"])
def test_an_empty_inner_type_is_not_a_type(declared: str):
    assert typecheck.compile_type(declared) is None
