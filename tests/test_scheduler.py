# SPDX-License-Identifier: Apache-2.0
"""The token-flow scheduler on its own: a chain of steps, routes, state, the step limit, events, context.

Forks, joins, merges, finals, replay and regions have their own files (test_token_flow.py, test_regions.py).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
from core_support import activity, chain, control, fails, keys, record, run, without_order, writes

from mbse_runtime import compose, context, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import BudgetExceeded, StepLimitError
from mbse_runtime.graph import END, Activity, Catch, Node
from mbse_runtime.keys import Key

# --- a chain ------------------------------------------------------------------------------------------------------


def test_a_chain_runs_its_steps_in_order():
    act = activity([writes("a"), writes("b"), writes("c")], ("a", "b"), ("b", "c"))
    assert run(act, {"log": ["in"]})["log"] == ["in", "a", "b", "c"]


def test_a_step_with_no_way_out_ends_its_flow_and_the_run_ends_with_its_state():
    assert run(activity([writes("a", x=3)]))["x"] == 3


def test_a_step_gets_a_copy_of_its_flows_state_whose_changes_go_nowhere():
    def step(state):
        state["log"].append("sneaky")
        state["seen"]["k"] = 1
        return {"x": 1}

    out = run(activity([Node("a", step), writes("b")], ("a", "b")))
    assert out["log"] == ["b"] and out["seen"] == {}


def test_a_step_runs_as_often_as_a_flow_reaches_it():
    rounds = {"n": 0}

    def again(state):
        rounds["n"] += 1
        return END if rounds["n"] == 3 else "a"

    assert run(activity([writes("a")], ("a", "a"), routes={"a": again}))["log"] == ["a", "a", "a"]


# --- routes -------------------------------------------------------------------------------------------------------


def test_a_route_runs_after_its_step_on_the_flows_new_state():
    seen = {}

    def route(state):
        seen.update(x=state["x"], log=state["log"])
        return END

    run(activity([writes("a", x=1)], routes={"a": route}))
    assert seen == {"x": 1, "log": ["a"]}


def test_a_route_may_be_async_and_may_choose_a_control_node():
    async def route(state):
        return "end"

    act = activity([writes("a"), control("end", "flow_final")], ("a", "end"), routes={"a": route})
    assert run(act)["log"] == ["a"]


def test_a_route_to_an_unknown_step_is_a_routing_failure_of_its_node():
    with pytest.raises(ValueError, match="'nowhere'") as caught:
        run(activity([writes("a")], routes={"a": lambda state: "nowhere"}))
    assert caught.value.mbse_type == "routing"


def test_entry_overrides_the_activitys_start_nodes():
    act = activity([writes("a"), writes("b")], entries=("a",))
    assert run(act, entry=("b",))["log"] == ["b"]
    with pytest.raises(ValueError, match="'zzz'"):
        run(act, entry=("zzz",))


# --- state --------------------------------------------------------------------------------------------------------


def test_the_input_goes_through_the_reducers():
    table = keys(Key("last2", [], reducer="append", window=2), Key("more", ["default"], reducer="append"))
    out = run(activity([writes("a")], keys=table), {"log": ["in"], "last2": [1, 2, 3], "seen": {"k": 1}})
    assert out["log"] == ["in", "a"]
    assert out["last2"] == [2, 3]
    assert out["seen"] == {"k": 1}
    assert out["more"] == ["default"]  # not given: the key's default


def test_a_step_gets_only_its_activitys_keys_and_writes_only_those():
    seen = {}

    def step(state):
        seen.update(state)
        return {"x": 5, "unknown": 1}

    out = run(activity([Node("a", step)]), {"x": 1, "other_activity_local": "secret"})
    assert "other_activity_local" not in seen and seen["x"] == 1
    assert out["x"] == 5 and "unknown" not in out and "other_activity_local" not in out
    assert list(out) == list(keys())  # key order: the table's


def test_a_windowed_key_keeps_its_newest_items():
    table = keys(Key("last2", [], reducer="append", window=2))
    assert run(activity([writes("a", last2=[4, 5, 6])], keys=table))["last2"] == [5, 6]


def test_a_step_that_returns_no_dict_fails():
    with pytest.raises(TypeError, match="expected a dict"):
        run(activity([Node("a", lambda state: [1])]))
    assert run(activity([Node("a", lambda state: None)]))["x"] == 0


# --- the step limit -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("length", "fine"), [(1, True), (3, True), (4, True), (5, False), (8, False)])
def test_max_steps_counts_the_steps_that_start(length, fine):
    act = chain(length, max_steps=4)
    if fine:
        assert len(run(act)["log"]) == length
        return
    seen = record("node_finished")
    with pytest.raises(StepLimitError) as caught:
        run(act)
    assert len(seen) == 4  # four ran; the fifth did not start
    assert isinstance(caught.value, RecursionError)
    assert str(caught.value) == (
        "«activity» Main reached its step limit (4 steps; Max steps per run). Raise the limit, or check for a loop that never ends."
    )


def test_a_run_counts_its_own_steps_against_its_own_limit():
    inner = chain(5, max_steps=5)

    async def calls(state):
        update, _ = await compose.call(inner, state)
        return update

    # the caller allows 2 steps: the call is one of them, the 5 steps of the callee are the callee's
    assert len(run(activity([Node("a", calls), writes("b")], ("a", "b"), max_steps=2))["log"]) == 6


def test_a_called_run_that_hits_its_limit_fails_the_calling_step_where_recursion_error_catches_it():
    async def calls(state):
        update, _ = await compose.call(chain(5, max_steps=2), state)
        return update

    nodes = [Node("a", calls, catch=(Catch(("RecursionError",), "h"),)), writes("h")]
    out = run(activity(nodes))
    assert out["log"] == ["h"] and "step limit" in out["error"]["message"]


# --- events -------------------------------------------------------------------------------------------------------


def test_events_are_those_of_the_live_export():
    seen = record()
    nodes = [Node("a", lambda s: {"log": ["a"], "x": 1}, id="node_a"), Node("route", lambda s: {}), writes("end")]
    run(activity(nodes, ("a", "route"), ("route", "end")), {"x": 0})
    assert [event["type"] for event in seen] == [
        "state",
        "node_started",
        "node_finished",
        "state",
        "node_started",
        "node_finished",  # nothing written: no state event
        "node_started",
        "node_finished",
        "state",
    ]
    assert without_order(seen[1]) == {"type": "node_started", "run_path": "Main#1", "activity": "Main", "node": "node_a"}
    finished = without_order(seen[2])
    assert isinstance(finished.pop("duration"), float)
    assert finished == {
        "type": "node_finished",
        "run_path": "Main#1",
        "activity": "Main",
        "node": "node_a",
        "keys": ["log", "x"],
        "error": None,
        "next": ["route"],
    }
    assert [event["seq"] for event in seen] == list(range(seen[0]["seq"], seen[0]["seq"] + len(seen)))
    assert seen[0]["values"] == {"x": 0}  # the input: only the keys given
    assert seen[3]["activity"] == "Main"
    assert seen[3]["values"] == {"log": ["a"], "x": 1}  # only the keys the step wrote, with their new values
    assert seen[4]["node"] == "route"  # no id: the name


def test_a_failure_finishes_its_node_with_the_error():
    seen = record("node_finished")
    with pytest.raises(RuntimeError):
        run(activity([Node("a", fails(RuntimeError("broken")), id="node_a")]))
    assert [(e["node"], e["keys"], e["error"], e["next"]) for e in seen] == [("node_a", [], "broken", [])]


def test_a_caught_failure_finishes_the_node_once_with_the_error_and_its_handlers_id():
    seen = record("node_finished", "error_caught")
    nodes = [Node("a", fails(RuntimeError("broken")), id="node_a", catch=(Catch(("any",), END),))]
    run(activity(nodes))
    assert [(e["type"], e["node"]) for e in seen] == [("node_finished", "node_a"), ("error_caught", "node_a")]
    assert (seen[0]["keys"], seen[0]["error"], seen[0]["next"]) == (["error"], "broken", ["__end__"])


def test_node_finished_names_where_the_flow_goes_on():
    """`next`: names the target nodes the flow advances to - a route's choice, an edge, a caught failure's handler, the end."""
    seen = record("node_finished")
    nodes = [
        Node("a", lambda s: {"x": 1}, id="node_a"),
        Node("b", fails(ValueError("no")), id="node_b", catch=(Catch(("any",), "h", key=None),)),
        Node("h", lambda s: {}, id="node_h"),
        Node("c", lambda s: {}, id="node_c"),
    ]
    act = Activity("Main", keys(), nodes, edges=[("a", "b"), ("h", "c")], routes={"a": lambda s: "b"}, entries=("a",))
    asyncio.run(scheduler.run_activity(current(), act, {}))
    assert {event["node"]: event["next"] for event in seen} == {
        "node_a": ["node_b"],
        "node_b": ["node_h"],
        "node_h": ["node_c"],
        "node_c": ["__end__"],
    }


# --- context, threads, resources ----------------------------------------------------------------------------------


def test_a_sync_step_runs_in_a_worker_thread_with_the_context_and_does_not_block_the_loop():
    seen = {}
    loop_turned = threading.Event()

    def blocking(state):
        seen.update(thread=threading.current_thread(), node=context.current_node(), path=context.run_path())
        seen["unblocked"] = loop_turned.wait(5)  # only the event loop can set it
        return {}

    async def sibling(state):
        await asyncio.sleep(POLL)
        loop_turned.set()
        return {}

    run(activity([Node("a", blocking, title="Block", id="node_a"), Node("b", sibling)], entries=("a", "b")))
    assert seen["thread"] is not threading.main_thread()
    assert (seen["node"].name, seen["node"].title, seen["node"].id, seen["path"]) == ("a", "Block", "node_a", "Main#1")
    assert seen["unblocked"]


def test_run_and_node_context_and_extra_updates():
    seen = {}

    async def step(state):
        node = context.current_node()
        seen.update(run=context.current_run(), value=context.run_state()["x"])
        with pytest.raises(TypeError):
            node.state["x"] = 9
        node.extra["log"] = ["from a helper"]
        return {"x": 2}

    out = run(activity([Node("a", step)]), {"x": 1}, path="Main#7")
    assert (seen["run"].path, seen["run"].activity, seen["run"].depth, seen["value"]) == ("Main#7", "Main", 0, 1)
    assert (out["x"], out["log"]) == (2, ["from a helper"])
    assert context.current_run() is None and context.current_node() is None


def test_a_step_without_an_id_is_identified_by_its_name():
    seen = {}

    async def step(state):
        seen["id"] = context.current_node().id

    run(activity([Node("a", step)]))
    assert seen == {"id": "a"}


@pytest.mark.parametrize("error", [None, RuntimeError("failed"), BudgetExceeded("budget")])
def test_a_top_level_run_always_closes_its_resources(error):
    closed = []

    async def step(state):
        async def close():
            closed.append(True)

        context.resources().on_close(close)
        if error is not None:
            raise error

    act = activity([Node("a", step)])
    if error is None:
        run(act)
    else:
        with pytest.raises(type(error)):
            run(act)
    assert closed == [True]


def test_a_cancelled_run_cancels_its_steps_and_closes_its_resources():
    log = []

    async def step(state):
        async def close():
            log.append("closed")

        context.resources().on_close(close)
        try:
            await asyncio.sleep(60)
        finally:
            log.append("step stopped")

    async def go():
        task = asyncio.create_task(scheduler.run_activity(current(), activity([Node("a", step)]), {}))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert log == ["step stopped", "closed"]


def test_node_hooks_are_called():
    log = []

    class Hooks:
        @staticmethod
        async def on_node_start(run, node):
            log.append(("start", run.path, node.name))

        @staticmethod
        def on_node_end(run, node, update, error):
            log.append(("end", node.name, update, error and str(error)))

    current().hooks.use(Hooks)
    nodes = [writes("a"), Node("b", fails(ValueError("no")), catch=(Catch(("any",), END, key=None),))]
    run(activity(nodes, ("a", "b")))
    assert log == [("start", "Main#1", "a"), ("end", "a", {"log": ["a"]}, None), ("start", "Main#1", "b"), ("end", "b", {}, "no")]


def test_a_stop_iteration_in_a_sync_step_is_a_failure_not_a_hang():
    with pytest.raises(RuntimeError):
        run(activity([Node("a", lambda state: next(iter([])))]))


# --- descriptions -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"nodes": [writes("a"), writes("a")]},
        {"nodes": [writes("a")], "edges": [("a", "b")]},
        {"nodes": [writes("a")], "edges": [(("a", "b"), "a")]},
        {"nodes": [writes("a")], "routes": {"b": lambda state: "a"}},
        {"nodes": [writes("a")], "entries": ("b",)},
        {"nodes": [Node("a", lambda s: {}, catch=(Catch(("any",), "b"),))]},
        {"nodes": [Node("a", lambda s: {}, catch=(Catch(("any",), END, region="r"),))]},
        {"nodes": [control("f", "fork_it")]},
    ],
)
def test_a_broken_description_is_refused(options):
    described: dict[str, Any] = {"name": "Main", "keys": keys(), **options}
    with pytest.raises(ValueError):
        Activity(**described)
