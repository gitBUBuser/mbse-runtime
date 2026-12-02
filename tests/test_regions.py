# SPDX-License-Identifier: Apache-2.0
"""Try regions: a region clause cancels every other flow inside the region; the handler's flow goes on."""

from __future__ import annotations

import asyncio

import pytest
from core_support import activity, control, fails, record, run, writes

from mbse_runtime import compose
from mbse_runtime.graph import Catch, Node, Region

REGION = Catch(("any",), "h", "error", "r")


def region(*names, name="r"):
    return {"regions": [Region(name, frozenset(names))]}


def slow(name, seconds=30.0, ran=None):
    async def step(state):
        await asyncio.sleep(seconds)
        if ran is not None:
            ran.append(name)
        return {"log": [name]}

    return Node(name, step)


def test_a_region_clause_cancels_a_running_flow_in_the_region_and_the_handler_goes_on():
    ran = []
    seen = record("region_cancelled", "node_finished")
    nodes = [control("f", "fork"), slow("g", ran=ran), Node("bad", fails(ValueError("bad")), catch=(REGION,)), writes("h")]
    act = activity(nodes, ("f", "g"), ("f", "bad"), entries=("f",), **region("g", "bad"))
    out = run(act)
    assert ran == [] and out["log"] == ["h"]  # g was cut off: it never wrote
    assert out["error"]["step"] == "bad"
    cancelled = [event for event in seen if event["type"] == "region_cancelled"]
    assert [(e["node"], e["region"], e["cancelled"]) for e in cancelled] == [("bad", "r", ["g"])]
    assert "g" not in [event["node"] for event in seen if event["type"] == "node_finished"]


def test_a_flow_that_already_ended_in_the_region_keeps_its_writes():
    async def late_failure(state):
        await asyncio.sleep(0.02)
        raise ValueError("bad")

    nodes = [control("f", "fork"), writes("g"), Node("bad", late_failure, catch=(REGION,)), writes("h")]
    out = run(activity(nodes, ("f", "g"), ("f", "bad"), entries=("f",), **region("g", "bad")))
    assert out["log"] == ["g", "h"]


def test_flows_outside_the_region_are_not_touched():
    ran = []
    nodes = [control("f", "fork"), slow("outside", 0.05, ran), Node("bad", fails(ValueError("bad")), catch=(REGION,)), writes("h")]
    out = run(activity(nodes, ("f", "outside"), ("f", "bad"), entries=("f",), **region("bad")))
    assert ran == ["outside"]
    assert sorted(out["log"]) == ["h", "outside"]


def test_a_flow_waiting_at_a_join_inside_the_region_is_dropped():
    seen = record("region_cancelled")

    async def late_failure(state):
        await asyncio.sleep(0.02)
        raise ValueError("bad")

    nodes = [control("f", "fork"), writes("g"), Node("bad", late_failure, catch=(REGION,)), control("j", "join"), writes("c"),
             writes("h")]
    act = activity(nodes, ("f", "g"), ("f", "bad"), ("g", "j"), ("bad", "j"), ("j", "c"), entries=("f",),
                   **region("g", "bad", "j"))
    out = run(act)
    assert out["log"] == ["h"]  # g's flow sat in the join's queue: dropped with its write
    assert [event["cancelled"] for event in seen] == [["j"]]


def test_a_cancelled_call_step_stops_its_nested_run():
    seen = record("run_finished")
    inner = activity([slow("i")], entries=("i",))

    async def calls(state):
        update, _ = await compose.call(inner, state)
        return update

    nodes = [control("f", "fork"), Node("call", calls), Node("bad", fails(ValueError("bad")), catch=(REGION,)), writes("h")]
    out = run(activity(nodes, ("f", "call"), ("f", "bad"), entries=("f",), **region("call", "bad")))
    assert out["log"] == ["h"]
    assert [(e["run_path"], e["error"]) for e in seen] == [("Main#1/call", "cancelled")]


def test_a_steps_own_clause_comes_before_the_region():
    nodes = [Node("f", fails(ValueError("bad")), catch=(Catch(("ValueError",), "own"), REGION)), writes("own"), writes("h")]
    seen = record("region_cancelled")
    out = run(activity(nodes, entries=("f",), **region("f")))
    assert out["log"] == ["own"] and seen == []


def test_parallel_failures_may_cancel_different_regions():
    bad = Node("f", fails(ValueError("bad")), catch=(Catch(("any",), "h", None, "r"),))
    other = Node("g", fails(ValueError("bad")), catch=(Catch(("any",), "h2", None, "s"),))
    nodes = [control("fk", "fork"), bad, other, writes("h"), writes("h2")]
    seen = record("region_cancelled")
    out = run(activity(nodes, ("fk", "f"), ("fk", "g"), entries=("fk",),
                       regions=[Region("r", frozenset({"f"})), Region("s", frozenset({"g"}))]))
    assert sorted(out["log"]) == ["h", "h2"]
    assert [(e["node"], e["region"], e["cancelled"]) for e in seen] == [("f", "r", []), ("g", "s", [])]


def test_a_region_can_be_entered_and_cancelled_again_by_a_loop():
    tries = []

    async def flaky(state):
        tries.append(1)
        if len(tries) == 1:
            raise ValueError("bad")
        return {"log": ["f"]}

    nodes = [writes("enter"), Node("f", flaky, catch=(Catch(("any",), "h", "error", "r"),)), writes("h"), writes("done")]
    act = activity(nodes, ("enter", "f"), ("f", "done"), ("h", "enter"), entries=("enter",), **region("enter", "f"))
    assert run(act)["log"] == ["enter", "h", "enter", "f", "done"]


def test_a_clause_naming_a_region_the_activity_does_not_have_is_refused():
    with pytest.raises(ValueError, match="region 'r'"):
        activity([Node("f", fails(ValueError("bad")), catch=(REGION,)), writes("h")], entries=("f",))


def test_a_region_with_two_protected_steps_is_one_way_into_its_handler():
    # every protected step carries the region's clause; the handler is still reached one way (the checker's count)
    nodes = [Node("s1", fails(ValueError("bad")), catch=(REGION,)), Node("s2", writes("s2").fn, catch=(REGION,)), writes("h")]
    out = run(activity(nodes, ("s2", "s1"), entries=("s2",), **region("s1", "s2")))
    assert out["log"] == ["s2", "h"] and out["error"]["step"] == "s1"


def test_two_steps_own_clauses_to_one_handler_are_two_ways_in():
    own = Catch(("any",), "h", "error")
    nodes = [Node("s1", fails(ValueError("bad")), catch=(own,)), Node("s2", writes("s2").fn, catch=(own,)), writes("h")]
    with pytest.raises(ValueError, match="'h'"):
        activity(nodes, ("s2", "s1"), entries=("s2",))
