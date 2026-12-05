# SPDX-License-Identifier: Apache-2.0
"""Failures: categories, clauses, the error dict, retries, what passes through untouched."""

from __future__ import annotations

import asyncio

import pytest
from core_support import activity, control, fails, keys, record, run, writes

from mbse_runtime import context, failures
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import ApprovalTimeout, BudgetExceeded, RecursionLimitError, RequirementViolation, StepLimitError
from mbse_runtime.graph import END, Catch, Node, Retry
from mbse_runtime.keys import Key


@pytest.fixture
def waits(monkeypatch):
    seen = []

    async def sleep(seconds, own=False):
        seen.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(current().clock, "sleep", sleep)
    return seen


class ClientTimeoutError(Exception):
    pass


def tagged(kind):
    error = ValueError("tagged")
    failures.tag(error, kind, "Inner")
    return error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RecursionLimitError("deep"), "recursion-limit"),
        (RequirementViolation("no"), "requirement-violated"),
        (TimeoutError("late"), "timeout"),
        (ApprovalTimeout("no answer"), "timeout"),
        (ClientTimeoutError("late"), "timeout"),
        (ValueError("bad"), "tool"),
        (StepLimitError("loop"), "tool"),
        (tagged("llm"), "llm"),
    ],
)
def test_categories(error, expected):
    assert failures.category(error, "tool") == expected


@pytest.mark.parametrize(
    ("types", "caught"),
    [
        (("any",), True),
        (("llm",), True),
        (("tool", "timeout"), False),
        (("ValueError",), True),
        (("builtins.ValueError",), True),
        (("some.other.ValueError",), True),
        (("Exception",), True),
        (("KeyError",), False),
        (("python",), False),
        ((), False),
    ],
)
def test_catches_by_category_or_class_name(types, caught):
    assert failures.catches(ValueError("bad"), "llm", types) is caught


def test_a_category_name_is_never_a_class_name():
    timeout = type("timeout", (Exception,), {})("x")
    assert not failures.catches(timeout, "python", ("timeout",))


def test_a_failure_is_tagged_only_where_it_is_first_raised():
    error = ValueError("bad")
    failures.tag(error, "tool", "First")
    failures.tag(error, "llm", "Second")
    assert (error.mbse_type, error.mbse_step) == ("tool", "First")


def test_the_error_dict():
    error = ValueError("bad")
    assert failures.error_info(error, "tool", "Step", 0) == {"type": "tool", "message": "bad", "step": "Step", "attempts": 1}
    error.mbse_code, error.mbse_inputs, error.mbse_traceback = "return 1/0", {"n": 1}, "ValueError: bad"
    info = failures.error_info(error, "python", "Step", 2)
    assert (info["code"], info["inputs"], info["traceback"]) == ("return 1/0", {"n": 1}, "ValueError: bad")


def test_the_first_matching_clause_continues_at_its_handler_and_the_failed_steps_edges_do_not_fire():
    catch = (Catch(("llm",), "p"), Catch(("python",), "q"), Catch(("any",), "p"))
    nodes = [Node("a", fails(ValueError("bad")), title="Step A", catch=catch), writes("p"), writes("q"), writes("next")]
    out = run(activity(nodes, ("a", "next")))
    assert out["log"] == ["q"]
    assert out["error"] == {"type": "python", "message": "bad", "step": "Step A", "attempts": 1}


def test_a_handlers_error_write_is_a_record_of_the_failed_step_and_the_flow_goes_on_at_the_handler():
    table = keys(Key("errors", [], reducer="append"))
    catch = (Catch(("any",), "h", key="errors"),)
    nodes = [writes("a"), Node("m", fails(ValueError("bad")), catch=catch), writes("z"), writes("h")]
    out = run(activity(nodes, ("a", "m"), ("m", "z"), keys=table))
    assert out["log"] == ["a", "h"]
    assert out["errors"] == [{"type": "python", "message": "bad", "step": "m", "attempts": 1}]


def test_a_failed_step_does_not_arrive_at_its_join_which_then_never_fires():
    seen = record("log")
    nodes = [
        control("f", "fork"),
        Node("a", fails(ValueError("bad")), catch=(Catch(("any",), "h"),)),
        writes("b"),
        control("j", "join"),
        writes("c"),
        writes("h"),
    ]
    act = activity(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "c"), entries=("f",))
    assert run(act)["log"] == ["h", "b"]  # branch order: a's branch (its handler) comes first
    assert [event["message"] for event in seen] == ["join 'j' never fired: 1 of 2 flows arrived"]


def test_a_clause_may_lead_into_a_fork_or_end_and_store_nothing():
    fork = [Node("a", fails(ValueError("bad")), catch=(Catch(("any",), "fk"),)), control("fk", "fork"), writes("p"), writes("q")]
    assert run(activity(fork, ("fk", "p"), ("fk", "q")))["log"] == ["p", "q"]
    end = [Node("a", fails(ValueError("bad")), catch=(Catch(("any",), END, key=None),))]
    assert run(activity(end))["error"] == {}


@pytest.mark.parametrize("catch", [(), (Catch(("timeout",), END),)])
def test_a_failure_nobody_catches_fails_the_run_at_once_and_cancels_its_siblings(catch):
    log = []

    async def slow(state):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            log.append("cancelled")
            raise

    error = ValueError("bad")
    nodes = [Node("a", fails(error), title="Step A", kind="tool", catch=catch), Node("b", slow), writes("after")]
    with pytest.raises(ValueError) as caught:
        run(activity(nodes, ("b", "after"), entries=("a", "b")))
    assert caught.value is error
    assert (error.mbse_type, error.mbse_step) == ("tool", "Step A")
    assert log == ["cancelled"]


def test_an_unguarded_step_does_not_tag_what_it_raises():
    error = ValueError("bad")
    with pytest.raises(ValueError):
        run(activity([Node("a", fails(error), guard=False)]))
    assert not hasattr(error, "mbse_type")


def test_retries_come_first_and_wait_interval_times_backoff(waits):
    catch = (Catch(("any",), "h"),)
    flaky = Node("a", fails(TimeoutError("late")), title="Step A", kind="llm", retry=Retry(4, 0.5, 3, ("timeout",)), catch=catch)
    out = run(activity([flaky, writes("h")]))
    assert waits == [0.5, 1.5, 4.5]
    assert out["error"] == {"type": "timeout", "message": "late", "step": "Step A", "attempts": 4}


def test_a_retry_only_repeats_the_types_it_names(waits):
    calls = []

    def step(state):
        calls.append(1)
        raise ValueError("bad")

    out = run(activity([Node("a", step, kind="llm", retry=Retry(3, 1, 2, ("timeout",)), catch=(Catch(("any",), END),))]))
    assert (len(calls), waits, out["error"]["attempts"]) == (1, [], 1)


def test_a_retry_that_works_writes_once_and_each_attempt_gets_a_fresh_node(waits):
    attempts = []

    async def step(state):
        node = context.current_node()
        attempts.append(node)
        node.extra["log"] = [f"try {len(attempts)}"]
        if len(attempts) < 3:
            raise RuntimeError("not yet")

    out = run(activity([Node("a", step, retry=Retry(3, 1))]))
    assert out["log"] == ["try 3"]
    assert len({id(node) for node in attempts}) == 3


def test_attempts_are_counted_per_execution():
    rounds = []

    def step(state):
        rounds.append(1)
        raise ValueError("bad")

    catch = (Catch(("any",), "again", key="error"),)
    node = Node("a", step, retry=Retry(2, 0, 1), catch=catch)
    again = writes("again")
    out = run(activity([node, again], ("again", "a"), routes={"again": lambda state: "a" if len(state["log"]) < 3 else END}))
    assert (len(rounds), out["error"]["attempts"]) == (6, 2)


def test_a_retry_wait_is_scaled_and_capped(monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(failures.asyncio, "sleep", sleep)
    monkeypatch.setenv("MBSE_TIME_SCALE", "0.5")
    asyncio.run(failures.wait_before_retry(current().clock, 10, 2, 2))
    asyncio.run(failures.wait_before_retry(current().clock, 100, 2, 4))
    assert slept == [10, 128]


def test_a_failing_route_is_a_routing_failure_of_its_step_that_its_clause_catches_without_a_retry(waits):
    def route(state):
        raise KeyError("no such field")

    calls = []

    def step(state):
        calls.append(1)
        return {"x": 5}

    catch = (Catch(("routing",), "h"),)
    nodes = [Node("a", step, title="Router", retry=Retry(3, 1, 2, ("any",)), catch=catch), writes("h"), control("done", "flow_final")]
    out = run(activity(nodes, ("a", "done"), routes={"a": route}))
    assert len(calls) == 1 and waits == []  # the step ran once: a route is never retried
    assert out["x"] == 5  # the step had succeeded: its write stays
    assert out["error"]["step"] == "Router" and out["error"]["type"] == "routing" and out["log"] == ["h"]
    assert failures.catches(KeyError("k"), "tool", ("KeyError",))


@pytest.mark.parametrize("stop", [BudgetExceeded("budget reached"), asyncio.CancelledError()])
def test_a_stop_passes_every_retry_and_clause_untouched(stop, waits):
    calls = []

    async def step(state):
        calls.append(1)
        raise stop

    node = Node("a", step, retry=Retry(3, 1), catch=(Catch(("any",), "h"),))
    with pytest.raises(type(stop)):
        run(activity([node, writes("h")]))
    assert (len(calls), waits) == (1, [])
    assert not hasattr(stop, "mbse_type")


def test_a_stop_wins_over_a_failure_that_finished_at_the_same_time():
    nodes = [Node("a", fails(ValueError("bad"))), Node("b", fails(BudgetExceeded("budget")))]
    with pytest.raises(BudgetExceeded):
        run(activity(nodes, entries=("a", "b")))
