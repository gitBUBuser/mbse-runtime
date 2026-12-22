# SPDX-License-Identifier: Apache-2.0
"""Loop and for_each regions (loops.py): rounds, items, places on the events, the policies when rounds run out, the
parallel write rule (at run time and at load time), and the round count an agent's tool loop shares."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from core_support import activity, control, keys, record, run, undescribed, writes

from mbse_runtime import compose, ide, loops, scheduler
from mbse_runtime.clock import POLL
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import ParallelWriteError, RoundsExhausted, StepLimitError
from mbse_runtime.failures import CATEGORIES
from mbse_runtime.graph import END, Activity, Catch, ForEach, ForEachResult, Loop, Node, Region
from mbse_runtime.handlers import HandlerRegistry
from mbse_runtime.ir import IrError, build, check
from mbse_runtime.ir import regions as ir_regions
from mbse_runtime.keys import Key
from mbse_runtime.runtime import Runtime, RuntimeConfig


def noop(name: str) -> Node:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        return {}

    return Node(name, step)


def counting(name: str = "s") -> Node:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"x": state["x"] + 1, "log": [name]}

    return Node(name, step)


def looping(
    until: int = 3, *, loop: Loop | None = None, catch: tuple[Catch, ...] = (), body: Node | None = None, more: Any = (), **options: Any
) -> Activity:
    """a -> loop [m (head) -> s (x += 1) -> r] -> done; r goes back to m until x reaches `until`."""
    nodes = [writes("a"), control("m", "merge"), body or counting(), noop("r"), writes("done"), *more]
    region = Region("loop", frozenset({"m", "s", "r"}), title="Tool loop", loop=loop or Loop("m", round_key="round"), catch=catch)
    return activity(
        nodes,
        ("a", "m"),
        ("m", "s"),
        ("s", "r"),
        ("r", "m"),
        ("r", "done"),
        *options.pop("edges", ()),
        routes={"r": lambda state: "done" if state["x"] >= until else "m"},
        keys=keys(Key("round", 0), *options.pop("more_keys", ())),
        regions=[region, *options.pop("regions", ())],
        **options,
    )


EACH_KEYS = (Key("items", []), Key("item", "before"), Key("i", -1), Key("d"), Key("doubled", []), Key("total", 0))


def each(body: Node, *, spec: ForEach, more: Any = (), **options: Any) -> Activity:
    """a -> for_each [body] -> done."""
    return activity(
        [writes("a"), body, writes("done"), *more],
        ("a", body.name),
        (body.name, "done"),
        keys=keys(*EACH_KEYS),
        regions=[Region("each", frozenset({body.name}), title="Each", for_each=spec)],
        **options,
    )


def spec(**options: Any) -> ForEach:
    return ForEach(
        lambda state: state["items"],
        item_key="item",
        index_key="i",
        locals=("d",),
        results=(ForEachResult("doubled", "d"),),
        **options,
    )


def doubling() -> Node:
    async def step(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [f"w{state['i']}"], "d": state["item"] * 2, "total": state["total"] + state["item"]}

    return Node("w", step)


def of(seen: list[dict[str, Any]], kind: str, node: str) -> list[dict[str, Any]]:
    return [e for e in seen if e["type"] == kind and e.get("node") == node]


# --- the round count -----------------------------------------------------------------------------------------------------


def test_the_round_count_runs_from_one_to_its_most_and_knows_its_last():
    rounds = loops.Rounds(3)
    assert list(rounds) == [1, 2, 3]
    assert [rounds.last(n) for n in rounds] == [False, False, True]
    assert loops.max_rounds(None) == 10
    assert loops.max_rounds(4) == 4
    for bad in (0, -1, True, 2.5, "3"):
        with pytest.raises(ValueError, match="a whole number of at least 1"):
            loops.max_rounds(bad, "Tool loop: ")
    assert (loops.used(1), loops.used(5), loops.used(1, "tool round")) == ("its only round", "all 5 rounds", "its only tool round")


def test_the_category_of_rounds_that_run_out_is_one_a_clause_can_name():
    assert "rounds-exhausted" in CATEGORIES
    assert RoundsExhausted("x").mbse_category == "rounds-exhausted"


# --- loops ---------------------------------------------------------------------------------------------------------------


def test_a_loop_repeats_its_body_until_a_guard_leads_out_and_its_steps_report_their_round():
    seen = record("node_started", "state", "flow")
    out = run(looping(3))
    assert (out["x"], out["round"], out["log"]) == (3, 3, ["a", "s", "s", "s", "done"])
    started = of(seen, "node_started", "s")
    assert [(e["run_path"], e["path"], e["round"], e["rounds"]) for e in started] == [
        ("Main#1", "Main#1/loop#1", 1, 10),
        ("Main#1", "Main#1/loop#2", 2, 10),
        ("Main#1", "Main#1/loop#3", 3, 10),
    ]
    assert "path" not in of(seen, "node_started", "a")[0] and "path" not in of(seen, "node_started", "done")[0]
    assert [(e["path"], e["values"]) for e in seen if e["type"] == "state" and "round" in e["values"]] == [
        ("Main#1/loop#1", {"round": 1}),
        ("Main#1/loop#2", {"round": 2}),
        ("Main#1/loop#3", {"round": 3}),
    ]


def test_a_loop_is_no_step_it_never_counts_against_the_step_limit():
    assert run(looping(3, max_steps=8))["x"] == 3  # a, 3 x (s, r), done: the head and the region never count
    with pytest.raises(StepLimitError):
        run(looping(3, max_steps=7))


def test_rounds_that_run_out_fail_the_loop_before_another_round_starts():
    ran: list[int] = []

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        ran.append(state["round"])
        return {"x": state["x"] + 1}

    with pytest.raises(RoundsExhausted) as raised:
        run(looping(99, loop=Loop("m", max_rounds=2, round_key="round"), body=Node("s", step)))
    assert ran == [1, 2]
    assert str(raised.value) == (
        "Tool loop used all 2 rounds: round 3 was not started (when_rounds_run_out is fail). Raise max_rounds, or end the loop sooner."
    )


def test_the_loops_own_clause_takes_its_failure_and_names_the_loop():
    seen = record("error_caught", "node_started")
    clause = Catch(("rounds-exhausted",), "h", "error")
    out = run(looping(99, loop=Loop("m", max_rounds=1), catch=(clause,), more=[writes("h")]))
    assert out["log"] == ["a", "s", "h"] and out["x"] == 1
    assert (out["error"]["type"], out["error"]["step"]) == ("rounds-exhausted", "Tool loop")
    assert "used its only round: round 2 was not started" in out["error"]["message"]
    (caught,) = [e for e in seen if e["type"] == "error_caught"]
    assert (caught["node"], caught["goto"], caught["error_type"], "path" in caught) == ("loop", ["h"], "RoundsExhausted", False)


def test_a_try_region_clause_on_a_loop_cancels_the_try_regions_other_flows():
    seen = record("region_cancelled")

    async def slow(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(30)
        return {"log": ["slow"]}

    clause = Catch(("any",), "h", "error", "t")
    act = looping(
        99,
        loop=Loop("m", max_rounds=2),
        catch=(clause,),
        more=[control("f", "fork"), Node("slow", slow), writes("h")],
        entries=("f",),
        edges=[("f", "a"), ("f", "slow")],
        regions=[Region("t", frozenset({"a", "m", "s", "r", "slow"}))],
    )
    out = run(act)
    assert out["log"] == ["a", "s", "s", "h"]
    assert [(e["node"], e["region"], e["cancelled"]) for e in seen] == [("loop", "t", ["slow"])]


def test_rounds_that_run_out_with_return_last_warn_and_the_flow_goes_on_as_the_last_round_left_it():
    seen = record("log")
    out = run(looping(99, loop=Loop("m", max_rounds=2, when_rounds_run_out=lambda state: "return_last", round_key="round")))
    assert (out["x"], out["round"], out["log"]) == (2, 2, ["a", "s", "s", "done"])
    (warning,) = seen
    assert {k: warning[k] for k in ("level", "node", "region", "round", "rounds", "run_path")} == {
        "level": "warning",
        "node": "warn_rounds",
        "region": "loop",
        "round": 2,
        "rounds": 2,
        "run_path": "Main#1",
    }
    assert warning["message"] == (
        "Tool loop used all 2 rounds: round 3 was not started. The flow goes on with the keys as round 2 left them."
    )
    assert "path" not in warning  # the loop is not inside another region


def test_a_loop_input_it_cannot_use_is_its_own_failure_in_the_python_category():
    clause = Catch(("python",), "h", "error")
    out = run(looping(3, loop=Loop("m", when_rounds_run_out="sometimes"), catch=(clause,), more=[writes("h")]))
    assert out["log"] == ["a", "h"]
    assert out["error"]["type"] == "python" and "when_rounds_run_out is 'sometimes'" in out["error"]["message"]
    with pytest.raises(ValueError, match="max_rounds is 0"):
        run(looping(3, loop=Loop("m", max_rounds=0)))


def test_a_call_inside_a_loop_starts_its_run_at_the_steps_place():
    seen = record("run_started")
    inner = activity([writes("i")], entries=("i",))

    async def calls(state: dict[str, Any]) -> dict[str, Any]:
        await compose.call(inner, state)
        return {"x": state["x"] + 1}

    run(looping(2, body=Node("s", calls)))
    assert [e["run_path"] for e in seen] == ["Main#1/loop#1/s", "Main#1/loop#2/s"]


def test_debug_stepping_holds_a_loops_step_in_every_round_and_names_its_place():
    seen = record("paused")
    current().debug.stepping = True

    async def go() -> dict[str, Any]:
        task = asyncio.create_task(scheduler.run_activity(current(), looping(2), {}))
        for _ in range(20):
            count = len(seen)
            deadline = asyncio.get_running_loop().time() + 5
            while not task.done() and len(seen) == count:
                assert asyncio.get_running_loop().time() < deadline, "nothing was held"
                await asyncio.sleep(POLL)
            if task.done():
                break
            ide.command(current(), "step", {})
        return await task

    assert asyncio.run(go())["x"] == 2
    held = [(e["node"], e.get("path")) for e in seen]
    assert ("s", "Main#1/loop#1") in held and ("s", "Main#1/loop#2") in held and ("a", None) in held
    assert all(h.get("path") == e.get("path") for e in seen for h in e["held"] if h["node"] == e["node"])


# --- for_each ------------------------------------------------------------------------------------------------------------


def test_a_sequential_for_each_runs_its_items_in_order_and_restores_the_items_own_keys():
    seen = record("node_started")
    out = run(each(doubling(), spec=spec()), {"items": [1, 2, 3]})
    assert out["log"] == ["a", "w0", "w1", "w2", "done"]
    assert (out["doubled"], out["total"]) == ([2, 4, 6], 6)  # total: a plain key, carried from item to item
    assert (out["item"], out["i"], out["d"]) == ("before", -1, None)  # the item's own keys as before the for_each
    assert [(e["path"], e["item"]) for e in of(seen, "node_started", "w")] == [
        ("Main#1/each[0]", 0),
        ("Main#1/each[1]", 1),
        ("Main#1/each[2]", 2),
    ]


def test_a_for_each_with_no_items_goes_straight_on_with_empty_results():
    out = run(each(doubling(), spec=spec()), {"items": None, "doubled": ["old"]})
    assert (out["log"], out["doubled"]) == (["a", "done"], [])


def test_a_for_each_whose_items_are_not_a_list_fails_naming_it():
    with pytest.raises(TypeError, match="Each: items is a str, not a list"):
        run(each(doubling(), spec=spec()), {"items": "abc"})


def test_a_parallel_for_each_replays_its_items_writes_in_item_order():
    seen = record("node_finished")

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(state["item"])
        return {"log": [f"w{state['i']}"], "d": state["i"] * 10}

    out = run(each(Node("w", step), spec=spec(parallel=True)), {"items": [0.06, 0.02, 0.04]})
    assert [e["item"] for e in of(seen, "node_finished", "w")] == [1, 2, 0]  # they finished in their own time
    assert out["log"] == ["a", "w0", "w1", "w2", "done"]  # replayed in item order
    assert out["doubled"] == [0, 10, 20] and out["d"] is None


def test_a_parallel_for_each_runs_at_most_its_concurrency_at_once():
    active = 0
    most = 0

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, most
        active += 1
        most = max(most, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {"log": [state["i"]]}

    out = run(each(Node("w", step), spec=spec(parallel=True, concurrency=2)), {"items": list(range(5))})
    assert most == 2 and out["log"] == ["a", 0, 1, 2, 3, 4, "done"]


def test_a_caught_failure_whose_handler_lies_outside_a_parallel_for_each_stops_its_other_items():
    seen = record("region_cancelled")

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        if state["i"] == 1:
            raise ValueError("bad item")
        await asyncio.sleep(30)
        return {"log": [f"w{state['i']}"], "d": 1}

    body = Node("w", step, catch=(Catch(("any",), "h", "error"),))
    out = run(each(body, spec=spec(parallel=True), more=[writes("h")]), {"items": [1, 2, 3]})
    assert out["log"] == ["a", "h"] and out["error"]["message"] == "bad item"
    assert out["doubled"] == [] and (out["item"], out["i"]) == ("before", -1)  # no results; the own keys as before
    assert [(e["node"], e["region"], e["cancelled"], e["path"]) for e in seen] == [("w", "each", ["w"], "Main#1/each[1]")]


def test_a_step_that_reads_only_sees_its_own_items_state_and_the_items_own_keys_are_restored():
    """A read-only step runs on its flow's own state, not a copy: each parallel item's flow has a state of its own."""
    states: list[dict[str, Any]] = []

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        states.append(state)
        return {"log": [state["item"]["n"]], "d": state["item"]}

    items = [{"n": 1}, {"n": 2}]
    out = run(each(Node("w", step, reads_only=True), spec=spec(parallel=True)), {"items": items})
    assert len({id(state) for state in states}) == 2
    assert states[0]["item"] is not states[1]["item"] and all(state["item"] is not item for state, item in zip(states, items, strict=True))
    assert out["log"] == ["a", 1, 2, "done"] and out["doubled"] == items
    assert (out["item"], out["i"], out["d"]) == ("before", -1, None)
    states[0]["item"]["n"] = 99  # the state a read-only step saw is not the run's
    assert out["doubled"] == items and out["items"] == items


def test_a_flow_that_leaves_a_parallel_for_each_leaves_no_fork_open_round_after_round(monkeypatch: pytest.MonkeyPatch):
    """The items of a parallel for_each are the branches of one fork, which closes when the flow leaves: after a single
    item too, and when a clause whose handler lies outside stops an item. Nothing written after it has an open fork."""
    runs: list[Any] = []
    init = loops.Regions.__init__

    def keep(self: loops.Regions, run_: Any) -> None:  # the run whose records are checked
        runs.append(run_)
        init(self, run_)

    monkeypatch.setattr(loops.Regions, "__init__", keep)

    async def model(state: dict[str, Any]) -> dict[str, Any]:
        return {"calls": {1: ["t1"], 2: ["bad"], 3: ["t3"]}.get(state["round"], [])}

    async def tool(state: dict[str, Any]) -> dict[str, Any]:
        if state["item"] == "bad":
            raise ValueError("bad tool")
        return {"log": [state["item"]]}

    nodes = [writes("a"), control("m", "merge"), Node("llm", model), noop("route"), writes("answer")]
    nodes += [Node("tool", tool, catch=(Catch(("any",), "h", "error"),)), writes("h")]
    act = activity(
        nodes,
        ("a", "m"),
        ("m", "llm"),
        ("llm", "route"),
        ("route", "answer"),
        ("route", "tool"),
        ("tool", "m"),
        ("h", "m"),
        keys=keys(Key("round", 0), Key("calls", []), Key("item")),
        routes={"route": lambda s: "tool" if s["calls"] else "answer"},
        regions=[
            Region("loop", frozenset({"m", "llm", "route", "tool", "h"}), loop=Loop("m", round_key="round")),
            Region("tool_calls", frozenset({"tool"}), for_each=ForEach(lambda s: s["calls"], parallel=True, item_key="item")),
        ],
    )
    out = run(act)
    assert (out["log"], out["round"], out["error"]["message"]) == (["a", "t1", "h", "t3", "answer"], 4, "bad tool")
    (done,) = runs
    after = [r for r in done.records if r.key == "round" or r.label == "answer"]  # each round's start, and the answer
    assert len(after) == 5 and [r.open_frames for r in after] == [()] * 5
    with pytest.raises(ParallelWriteError, match="wrote 'total' in an item of the parallel for_each 'Each'"):
        run(each(doubling(), spec=spec(parallel=True)), {"items": [1, 2]})


def test_a_loop_around_a_for_each_names_both_places_as_a_tool_loop_does():
    """The shape of an agent's tool loop: a model call, then one tool call per call it asked for, until it asks none."""
    seen = record("node_started")

    async def model(state: dict[str, Any]) -> dict[str, Any]:
        return {"calls": [] if state["round"] == 3 else [f"t{state['round']}a", f"t{state['round']}b"]}

    async def tool(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [state["item"]]}

    nodes = [writes("a"), control("m", "merge"), Node("llm", model), noop("route"), Node("tool", tool), writes("answer")]
    act = activity(
        nodes,
        ("a", "m"),
        ("m", "llm"),
        ("llm", "route"),
        ("route", "answer"),
        ("route", "tool"),
        ("route", "m"),
        ("tool", "m"),
        keys=keys(Key("round", 0), Key("calls", []), Key("item")),
        routes={"route": lambda s: "answer" if not s["calls"] else ("tool" if s["round"] < 5 else "m")},
        regions=[
            Region("loop", frozenset({"m", "llm", "route", "tool"}), loop=Loop("m", max_rounds=5, round_key="round")),
            Region("tool_calls", frozenset({"tool"}), for_each=ForEach(lambda s: s["calls"], item_key="item")),
        ],
    )
    out = run(act)
    assert out["log"] == ["a", "t1a", "t1b", "t2a", "t2b", "answer"]
    assert [(e["path"], e["round"], e["rounds"], e["item"]) for e in of(seen, "node_started", "tool")] == [
        ("Main#1/loop#1/tool_calls[0]", 1, 5, 0),
        ("Main#1/loop#1/tool_calls[1]", 1, 5, 1),
        ("Main#1/loop#2/tool_calls[0]", 2, 5, 0),
        ("Main#1/loop#2/tool_calls[1]", 2, 5, 1),
    ]
    assert [e["path"] for e in of(seen, "node_started", "llm")] == ["Main#1/loop#1", "Main#1/loop#2", "Main#1/loop#3"]


# --- what the graph refuses ----------------------------------------------------------------------------------------------


def test_the_graph_refuses_a_loop_or_for_each_that_is_not_one_block():
    with pytest.raises(ValueError, match="the head 's' of loop 'loop' is not a merge inside it"):
        looping(3, loop=Loop("s"))
    with pytest.raises(ValueError, match="the start node 's' goes into loop 'loop' at 's': every way into a loop goes to its head"):
        looping(3, entries=("a", "s"))
    with pytest.raises(ValueError, match="for_each 'w' has the name of a node"):
        activity([writes("a"), writes("w")], ("a", "w"), regions=[Region("w", frozenset({"w"}), for_each=ForEach([1]))])
    with pytest.raises(ValueError, match="names the key 'log', which has the append reducer"):
        each(doubling(), spec=ForEach([1], parallel=True, item_key="log"))
    with pytest.raises(ValueError, match="names the key 'nope', which the activity does not have"):
        each(doubling(), spec=ForEach([1], locals=("nope",)))


# --- the load-time parallel write check -----------------------------------------------------------------------------------


def ir_activity(*nodes: dict[str, Any], parallel: bool = True, regions: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    body = [n["id"] for n in nodes]
    for_each = {"items": {"kind": "key", "key": "items"}, "parallel": parallel, "item_key": "item", "locals": ["d"]}
    return {
        "name": "Main",
        "nodes": list(nodes),
        "regions": [{"id": "r_each", "name": "each", "title": "Each", "nodes": body, "for_each": for_each}, *regions],
    }


def step(kind: str, node_id: str = "n1", **fields: Any) -> dict[str, Any]:
    return {"id": node_id, "name": node_id, "title": f"Step {node_id}", "kind": kind, **fields}


IR_KEYS = keys(*EACH_KEYS, Key("approved", [], reducer="append"), Key("answer"))
MODEL: dict[str, Any] = {
    "capabilities": [{"id": "cap_run", "approval": {"mode": "always", "allow": [], "memory_key": "approved"}}],
    "mcp": {},
    "activities": [{"id": "act_sub", "keys": [{"name": "answer", "shared": True}, {"name": "own", "shared": False}]}],
}


def refused(activity: dict[str, Any]) -> str:
    from mbse_runtime.ir.load import IrError

    with pytest.raises(IrError) as raised:
        ir_regions.check_parallel_writes(activity, MODEL, IR_KEYS)
    return str(raised.value)


def test_every_node_kind_of_the_schema_says_what_it_writes():
    schema = json.loads((resources.files("mbse_runtime") / "ir" / "schema.json").read_text(encoding="utf-8"))
    defs = schema["$defs"]
    kinds = {defs[ref["$ref"].split("/")[-1]]["properties"]["kind"]["const"] for ref in defs["Node"]["oneOf"]}
    assert set(ir_regions.WRITES) == kinds
    assert set(HandlerRegistry()) <= kinds  # every built-in step kind; a kind registered later is refused in a parallel body


def test_a_parallel_body_may_write_its_items_own_keys_and_keys_with_a_reducer():
    ir_regions.check_parallel_writes(
        ir_activity(
            step("assign", lines=[{"key": "d", "value": {}, "text": ""}, {"key": "log", "value": {}, "text": ""}]),
            step("code", "n2", form="pins", outputs=[{"pin": "p", "key": "item"}], catch=[{"types": ["any"], "goto": "n9", "key": "x"}]),
        ),
        MODEL,
        IR_KEYS,
    )  # x: the clause's handler lies outside the for_each, so its key is the one write
    ir_regions.check_parallel_writes(
        ir_activity(step("assign", lines=[{"key": "total", "value": {}, "text": ""}]), parallel=False), MODEL, IR_KEYS
    )


def test_a_parallel_body_that_may_write_a_plain_key_is_refused_naming_the_step_and_the_key():
    assert "Step n1 writes 'total', a plain key, inside the parallel for_each Each" in refused(
        ir_activity(step("assign", lines=[{"key": "total", "value": {}, "text": ""}]))
    )
    assert "'error'" in refused(ir_activity(step("pass", catch=[{"types": ["any"], "goto": END, "key": "error"}])))
    assert "'answer'" in refused(ir_activity(step("call", activity="act_sub", results=[])))  # what the callee may change
    agent = {"output": {"mode": "plain", "key": "log"}, "tools": [{"id": "cap_run"}]}
    ir_regions.check_parallel_writes(ir_activity(step("agent", agent=agent)), MODEL, IR_KEYS)  # approved: an append key
    loop = {"id": "r_loop", "name": "loop", "title": "Inner", "nodes": ["n1"], "loop": {"head": "n1", "round_key": "x"}}
    assert "region Inner writes 'x'" in refused(ir_activity(step("merge"), step("pass", "n2"), regions=(loop,)))


def test_a_direct_call_writes_only_the_memory_key_of_its_own_rule():
    """An unruled call writes nothing beyond its result key; a ruled one may add to its own rule's memory key only (the
    handle form and an agent may add to any); a per-tool rule without a key shadows its server's."""
    model = {
        **MODEL,
        "mcp": {
            "docs": {
                "approval": {"mode": "always", "allow": [], "memory_key": "approved"},
                "tool_approvals": {"quiet": {"mode": "always", "allow": []}},
            },
            "free": {},
        },
    }

    def writes(source: dict[str, Any], tool: str) -> tuple[str, ...]:
        call = step("call_tool", source=source, tool=tool, key="answer", arguments=[])
        return ir_regions.WRITES["call_tool"](call, ir_regions.Writing.of(model)) or ()

    assert writes({"capability": "cap_run"}, "x") == ("answer", "approved")
    assert writes({"server": "docs"}, "search") == ("answer", "approved")
    assert writes({"server": "docs"}, "quiet") == ("answer",)
    assert writes({"server": "free"}, "search") == ("answer",)
    assert writes({"capability": "cap_other"}, "x") == ("answer",)


def test_a_parallel_body_whose_writes_the_model_does_not_tell_is_refused():
    assert "a code step in the state form" in refused(ir_activity(step("code", form="state")))
    assert "a team step" in refused(ir_activity(step("team")))
    assert "a custom step" in refused(ir_activity(step("custom")))  # a kind a runtime registered: WRITES does not know it


def test_a_region_is_parsed_into_its_loop_or_for_each_and_clauses():
    names = {"n_m": "m", "n_s": "s", "n_h": "h"}

    def name_of(node_id: str, what: str) -> str:
        return END if node_id == END else names[node_id]

    def catch_of(clause: Mapping[str, Any]) -> Catch:
        return Catch(tuple(clause["types"]), name_of(clause["goto"], ""), clause["key"], None)

    loop = ir_regions.parse(
        {
            "id": "r1",
            "name": "loop",
            "title": "Tool loop",
            "nodes": ["n_m", "n_s"],
            "loop": {"head": "n_m", "max_rounds": {"kind": "lit", "value": 3}, "round_key": "round"},
            "catch": [{"types": ["rounds-exhausted"], "goto": "n_h", "key": "error", "region": None}],
        },
        name_of=name_of,
        catch_of=catch_of,
    )
    assert (loop.name, loop.id, loop.nodes, loop.label, loop.repeats) == ("loop", "r1", frozenset({"m", "s"}), "Tool loop", True)
    assert loop.loop is not None and (loop.loop.head, loop.loop.max_rounds({}), loop.loop.round_key) == ("m", 3, "round")
    assert loop.loop.when_rounds_run_out is None and loop.catch == (Catch(("rounds-exhausted",), "h", "error"),)
    for_each = ir_regions.parse(
        {
            "id": "r2",
            "name": "calls",
            "title": "",
            "nodes": ["n_s"],
            "for_each": {"items": {"kind": "key", "key": "c"}, "parallel": True, "results": [{"key": "out", "param": "d"}]},
        },
        name_of=name_of,
        catch_of=catch_of,
    )
    spec_ = for_each.for_each
    assert spec_ is not None and (spec_.items({"c": [1]}), spec_.parallel, spec_.concurrency, spec_.results) == (
        [1],
        True,
        None,
        (ForEachResult("out", "d"),),
    )
    try_region = ir_regions.parse({"id": "r3", "name": "t", "title": "T", "nodes": ["n_s"]}, name_of=name_of, catch_of=catch_of)
    assert (try_region.loop, try_region.for_each, try_region.catch, try_region.repeats) == (None, None, (), False)


# --- through the loader: an agent's tool loop as steps (fixtures/ir/standard_agent_tools), a scripted dry run ----------

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ir" / "standard_agent_tools"
PACKAGE = FIXTURE / "standard_agent_tools"


def dry_run(monkeypatch: pytest.MonkeyPatch, **defaults: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The fixture's program in a scripted dry run (its keys' defaults changed as given): Main's end state and the
    events."""
    model = json.loads((PACKAGE / "model.json").read_text(encoding="utf-8"))
    for key in model["activities"][0]["keys"]:
        if key["name"] in defaults:
            key["default"] = defaults[key["name"]]
    check(model)
    monkeypatch.syspath_prepend(str(FIXTURE))
    try:
        expressions = importlib.import_module("standard_agent_tools.expressions")
        manifest = build(model, package="standard_agent_tools", folder=str(PACKAGE), expressions=expressions, scripted=True)
        rt = Runtime(RuntimeConfig(environ={}, code="scripted"))
        seen: list[dict[str, Any]] = []
        rt.events.add_sink(seen.append)
        return asyncio.run(rt.run_program(manifest))["Main"], seen
    finally:
        for name in [m for m in sys.modules if m == "standard_agent_tools" or m.startswith("standard_agent_tools.")]:
            del sys.modules[name]


def started(seen: list[dict[str, Any]], node: str) -> list[tuple[Any, ...]]:
    return [(e.get("path"), e.get("round"), e.get("item")) for e in seen if e["type"] == "node_started" and e["node"] == node]


def test_the_tool_loop_as_steps_runs_its_rounds_and_tool_calls_and_answers(monkeypatch: pytest.MonkeyPatch):
    final, seen = dry_run(monkeypatch)
    assert (final["answer"], final["round"], final["call"]) == ("Bees, wasps and ants live here.", 3, None)  # call: own key
    tool_results = [m["parts"][0]["text"] for m in final["messages"] if m["role"] == "tool"]
    assert tool_results == ["2 bees", "1 wasp", "3 ants"]
    assert started(seen, "n_llm") == [("Main#1/loop#1", 1, None), ("Main#1/loop#2", 2, None), ("Main#1/loop#3", 3, None)]
    assert started(seen, "n_tool") == [
        ("Main#1/loop#1/tool_calls[0]", 1, 0),
        ("Main#1/loop#1/tool_calls[1]", 1, 1),
        ("Main#1/loop#2/tool_calls[0]", 2, 0),
    ]
    assert started(seen, "n_answer") == [(None, None, None)]
    assert [e for e in seen if e["type"] == "log"] == []
    assert [problem for event in seen for problem in undescribed(event)] == []


def test_the_tool_loop_as_steps_skips_the_last_rounds_tools_and_answers_with_return_last(monkeypatch: pytest.MonkeyPatch):
    final, seen = dry_run(monkeypatch, max_rounds=2)
    assert (final["answer"], final["round"]) == ("Ants too?", 2)  # the last round's text; its call to search never ran
    assert [m["parts"][0]["text"] for m in final["messages"] if m["role"] == "tool"] == ["2 bees", "1 wasp"]
    assert [e["path"] for e in seen if e["type"] == "node_started" and e["node"] == "n_tool"] == [
        "Main#1/loop#1/tool_calls[0]",
        "Main#1/loop#1/tool_calls[1]",
    ]
    (warning,) = [e for e in seen if e["type"] == "log"]
    assert (warning["node"], warning["region"], warning["round"], warning["rounds"]) == ("warn_rounds", "loop", 2, 2)
    assert warning["message"] == (
        "Tool loop used all 2 rounds: round 3 was not started. The flow goes on with the keys as round 2 left them."
    )
    assert [problem for event in seen for problem in undescribed(event)] == []


def test_the_tool_loop_as_steps_hands_rounds_that_run_out_with_fail_to_its_clause(monkeypatch: pytest.MonkeyPatch):
    final, seen = dry_run(monkeypatch, max_rounds=1, when_rounds_run_out="fail")
    assert final["answer"] == "No answer." and final["error"]["type"] == "rounds-exhausted"
    (caught,) = [e for e in seen if e["type"] == "error_caught"]
    assert (caught["node"], caught["goto"], caught["key"]) == ("r_loop", ["n_give_up"], "error")
    assert [problem for event in seen for problem in undescribed(event)] == []


def test_a_parallel_for_each_whose_body_writes_a_plain_key_is_refused_when_the_model_loads(monkeypatch: pytest.MonkeyPatch):
    model = json.loads((PACKAGE / "model.json").read_text(encoding="utf-8"))
    model["activities"][0]["regions"][1]["for_each"]["parallel"] = True
    model["activities"][0]["nodes"][4]["results"] = [{"key": "text", "param": "result"}]
    check(model)
    with pytest.raises(IrError, match="Call tool writes 'text', a plain key, inside the parallel for_each Tool calls"):
        build(model, package="standard_agent_tools", folder=str(PACKAGE), scripted=True)


def test_the_schema_refuses_a_region_field_it_does_not_know():
    model = json.loads((PACKAGE / "model.json").read_text(encoding="utf-8"))
    model["activities"][0]["regions"][0]["loop"]["until"] = {"kind": "lit", "value": True}
    with pytest.raises(IrError, match="until"):
        check(model)
