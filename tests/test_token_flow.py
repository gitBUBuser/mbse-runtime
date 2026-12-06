# SPDX-License-Identifier: Apache-2.0
"""Token flow: forks, joins, merges, finals, replay order and conflicts, the step limit, routing failures, the `flow` event
and the descriptions the graph refuses."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from core_support import activity, control, fails, keys, record, run, writes

from mbse_runtime import context, scheduler
from mbse_runtime.context import RunInfo
from mbse_runtime.errors import ParallelWriteError, StepLimitError
from mbse_runtime.graph import END, Activity, Catch, Control, Node, Retry
from mbse_runtime.keys import Key


def after(name: str, seconds: float, **update: Any) -> Node:
    """A step that logs its name after a wait."""

    async def step(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(seconds)
        return {"log": [name], **update}

    return Node(name, step)


def fork_join(*branches: Node, tail: str = "z") -> Activity:
    """entry fork -> every branch step -> join -> a tail step."""
    edges: list[tuple[str, str]] = []
    for branch in branches:
        edges += [("f", branch.name), (branch.name, "j")]
    return activity([control("f", "fork"), *branches, control("j", "join"), writes(tail)], *edges, ("j", tail), entries=("f",))


def run_nested(act: Activity, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """A nested run (run_started / run_finished are its own events)."""
    info = RunInfo(path="Main#1/x", activity=act.name, depth=1)
    return asyncio.run(scheduler.execute(context.runtime(), act, state or {}, run=info))


# --- fork and join ------------------------------------------------------------------------------------------------


def test_a_straight_chain_moves_one_token_to_the_end():
    act = activity([writes("a"), writes("b"), writes("c")], ("a", "b"), ("b", "c"))
    assert run(act, {"log": ["in"]})["log"] == ["in", "a", "b", "c"]


def test_a_fork_runs_its_branches_and_a_join_merges_their_state_in_branch_order():
    # b ends first, a last: the state is still in branch order
    act = fork_join(after("a", 0.03, seen={"a": 1}), after("b", 0.0, seen={"b": 2}))
    out = run(act)
    assert out["log"] == ["a", "b", "z"]
    assert out["seen"] == {"a": 1, "b": 2}


def test_two_branches_writing_one_plain_key_raise_even_with_equal_values():
    seen = record("log")
    act = fork_join(Node("a", lambda s: {"x": 1}, title="First"), Node("b", lambda s: {"x": 1}, title="Second"))
    with pytest.raises(ParallelWriteError) as caught:
        run(act)
    assert str(caught.value) == (
        "'First' and 'Second' both wrote 'x' in parallel branches. "
        "Give the key a reducer (append or merge), or let one step run after the other."
    )
    assert seen == []


def test_the_activitys_own_clauses_never_see_a_parallel_write():
    catch = (Catch(("any",), END),)
    act = fork_join(Node("a", lambda s: {"x": 1}, catch=catch), Node("b", lambda s: {"x": 2}, catch=catch))
    with pytest.raises(ParallelWriteError):
        run(act)


def test_a_slow_branch_does_not_hold_back_the_other():
    b_finished = asyncio.Event()
    order = []

    async def slow(state):
        await asyncio.wait_for(b_finished.wait(), 5)  # a superstep model would wait for b2 to end first, and deadlock
        order.append("a ends")
        return {"log": ["a"]}

    async def b1(state):
        order.append("b1")
        return {"log": ["b1"]}

    async def b2(state):
        order.append("b2")
        b_finished.set()
        return {"log": ["b2"]}

    nodes = [control("f", "fork"), Node("a", slow), Node("b1", b1), Node("b2", b2), control("j", "join")]
    act = activity(nodes, ("f", "a"), ("f", "b1"), ("b1", "b2"), ("a", "j"), ("b2", "j"), ("j", END), entries=("f",))
    out = run(act)
    assert order == ["b1", "b2", "a ends"]
    assert out["log"] == ["a", "b1", "b2"]


def test_a_branch_sees_only_its_own_state_until_the_join():
    seen = {}

    def a(state):
        return {"x": 1}

    def b(state):
        seen["b"] = (state["x"], state["log"])
        return {"y": 2}

    def tail(state):
        seen["z"] = (state["x"], state["y"])

    act = fork_join(Node("a", a), Node("b", b), tail="z")
    act = Activity(act.name, act.keys, [*[n for n in act.nodes if n.name != "z"], Node("z", tail)], act.edges, entries=act.entries)
    run(act, {"log": ["in"]})
    assert seen == {"b": (0, ["in"]), "z": (1, 2)}


def test_the_end_state_does_not_depend_on_timing():
    fast_first = run(fork_join(after("a", 0.0), after("b", 0.02)))
    slow_first = run(fork_join(after("a", 0.02), after("b", 0.0)))
    assert fast_first == slow_first


def test_a_nested_fork_in_a_branch_joins_inside_it_before_the_outer_join():
    nodes = [
        control("f1", "fork"),
        writes("A"),
        control("f2", "fork"),
        after("B", 0.02),
        writes("C"),
        control("j2", "join"),
        writes("D"),
        control("j1", "join"),
        writes("E"),
    ]
    edges = [
        ("f1", "A"),
        ("f1", "f2"),
        ("f2", "B"),
        ("f2", "C"),
        ("B", "j2"),
        ("C", "j2"),
        ("j2", "D"),
        ("A", "j1"),
        ("D", "j1"),
        ("j1", "E"),
    ]
    assert run(activity(nodes, *edges, entries=("f1",)))["log"] == ["A", "B", "C", "D", "E"]


def test_a_join_with_one_incoming_edge_and_no_fork_passes_the_flow_on():
    act = activity([writes("a"), control("j", "join"), writes("b")], ("a", "j"), ("j", "b"))
    assert run(act)["log"] == ["a", "b"]


# --- merge --------------------------------------------------------------------------------------------------------


def test_a_merge_passes_two_flows_and_the_step_after_it_runs_twice_each_on_its_own_branch_state():
    seen = []

    def after_merge(state):
        seen.append(sorted(state["seen"]))
        return {"log": [f"z{len(seen)}"]}

    nodes = [writes("e1", seen={"e1": 1}), writes("e2", seen={"e2": 2}), control("m", "merge"), Node("z", after_merge)]
    out = run(activity(nodes, ("e1", "m"), ("e2", "m"), ("m", "z"), entries=("e1", "e2")))
    assert seen == [["e1"], ["e2"]]
    assert out["seen"] == {"e1": 1, "e2": 2}
    assert out["log"] == ["e1", "z1", "e2", "z2"]


# --- finals -------------------------------------------------------------------------------------------------------


def test_a_flow_final_ends_one_branch_while_the_other_continues_and_its_writes_are_kept():
    nodes = [control("f", "fork"), writes("a"), control("end", "flow_final"), after("b1", 0.01), writes("b2")]
    out = run(activity(nodes, ("f", "a"), ("f", "b1"), ("a", "end"), ("b1", "b2"), entries=("f",)))
    assert out["log"] == ["a", "b1", "b2"]


def test_a_conflicting_plain_write_of_two_ended_branches_raises_at_the_end():
    nodes = [control("f", "fork"), Node("a", lambda s: {"x": 1}), control("end", "flow_final"), after("b", 0.01, x=2)]
    act = activity(nodes, ("f", "a"), ("f", "b"), ("a", "end"), entries=("f",))
    with pytest.raises(ParallelWriteError, match="'a' and 'b' both wrote 'x'"):
        run(act)


def test_an_activity_final_cancels_a_running_branch_and_drops_its_writes():
    ran = []
    seen = record("flow", "node_finished")

    async def slow(state):
        try:
            await asyncio.sleep(30)
        finally:
            ran.append("stopped")
        return {"log": ["slow"]}

    nodes = [
        control("f", "fork"),
        writes("a"),
        control("stop", "activity_final"),
        Node("slow", slow),
        writes("quick"),
        control("end", "flow_final"),
    ]
    act = activity(nodes, ("f", "quick"), ("f", "a"), ("f", "slow"), ("quick", "end"), ("a", "stop"), entries=("f",))
    out = run_nested(act)
    assert out["log"] == ["quick", "a"]  # quick ended before: kept; slow's writes never were
    assert ran == ["stopped"]
    assert "slow" not in [event["node"] for event in seen if event["type"] == "node_finished"]


def test_run_finished_names_what_an_activity_final_cut_off():
    seen = record("run_finished")

    async def slow(state):
        await asyncio.sleep(30)

    nodes = [control("f", "fork"), Node("slow", slow), writes("a"), control("stop", "activity_final")]
    out = run_nested(activity(nodes, ("f", "slow"), ("f", "a"), ("a", "stop"), entries=("f",)))
    assert out["log"] == ["a"]
    assert [(e["error"], e["cancelled"], e["state"]["log"]) for e in seen] == [(None, ["slow"], ["a"])]


def test_an_activity_final_with_nothing_running_reports_nothing_cut_off():
    seen = record("run_finished")
    run_nested(activity([writes("a"), control("stop", "activity_final")], ("a", "stop")))
    assert seen[0]["cancelled"] == []


def test_a_join_that_never_fires_logs_a_warning_and_its_tokens_count_as_ended():
    seen = record("log")
    nodes = [control("f", "fork"), writes("a"), writes("never"), Control("j", "join", title="Gather"), writes("z")]
    act = activity(nodes, ("f", "a"), ("a", "j"), ("never", "j"), ("j", "z"), entries=("f",))
    out = run(act)
    assert out["log"] == ["a"]  # a is waiting at the join; its write is kept, z never ran
    assert [(e["level"], e["message"]) for e in seen] == [("warning", "join 'Gather' never fired: 1 of 2 flows arrived")]


# --- entries ------------------------------------------------------------------------------------------------------


def test_several_entries_start_one_flow_each_and_end_in_entry_order():
    out = run(activity([after("a", 0.02), writes("b"), writes("c")], ("b", "c"), entries=("a", "b")))
    assert out["log"] == ["a", "b", "c"]


def test_two_entries_writing_one_plain_key_conflict():
    act = activity([Node("a", lambda s: {"x": 1}), Node("b", lambda s: {"x": 1})], entries=("a", "b"))
    with pytest.raises(ParallelWriteError):
        run(act)


def test_an_entry_may_be_a_control_node():
    nodes = [control("f", "fork"), writes("a"), writes("b")]
    assert run(activity(nodes, ("f", "a"), ("f", "b"), entries=("f",)))["log"] == ["a", "b"]


# --- the step limit -----------------------------------------------------------------------------------------------


def test_the_step_limit_is_exact_and_a_retry_does_not_count(monkeypatch):
    async def sleep(seconds, own=False):
        await asyncio.sleep(0)

    monkeypatch.setattr(context.runtime().clock, "sleep", sleep)
    seen = record("node_started")
    with pytest.raises(StepLimitError, match=r"step limit \(3 steps; Max steps per run\)"):
        run(activity([writes("a"), writes("b"), writes("c"), writes("d")], ("a", "b"), ("b", "c"), ("c", "d"), max_steps=3))
    assert [event["node"] for event in seen] == ["a", "b", "c"]
    tries = []

    def flaky(state):
        tries.append(1)
        if len(tries) < 3:
            raise ValueError("again")
        return {"log": ["a"]}

    out = run(activity([Node("a", flaky, retry=Retry(3, 0, 1)), writes("b")], ("a", "b"), max_steps=2))
    assert (len(tries), out["log"]) == (3, ["a", "b"])


def test_a_step_limit_failure_is_not_caught_by_the_steps_own_clauses():
    nodes = [writes("a"), Node("b", lambda s: {}, catch=(Catch(("any",), END),))]
    with pytest.raises(StepLimitError):
        run(activity(nodes, ("a", "b"), max_steps=1))


def test_a_router_and_every_step_of_a_branch_count_but_control_nodes_do_not():
    nodes = [control("f", "fork"), writes("a"), writes("b"), control("j", "join"), control("m", "merge")]
    act = activity(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "m"), ("m", END), entries=("f",), max_steps=2)
    assert run(act)["log"] == ["a", "b"]
    with pytest.raises(StepLimitError):
        run(activity(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "m"), ("m", END), entries=("f",), max_steps=1))


# --- routing failures ---------------------------------------------------------------------------------------------


def test_a_route_that_raises_is_a_routing_failure_that_is_not_retried_and_a_routing_clause_catches():
    ran = []

    def step(state):
        ran.append(1)
        return {"log": ["a"]}

    def route(state):
        raise KeyError("missing")

    nodes = [Node("a", step, title="Decide", retry=Retry(3, 0, 1), catch=(Catch(("routing",), "h"),)), writes("h")]
    out = run(activity(nodes, routes={"a": route}))
    assert len(ran) == 1
    assert out["error"]["type"] == "routing" and out["error"]["step"] == "Decide"
    assert out["log"] == ["a", "h"]


def test_a_route_failure_is_caught_by_any_but_not_by_another_category():
    def route(state):
        raise KeyError("missing")

    nodes = [Node("a", lambda s: {}, catch=(Catch(("tool", "llm"), "h"),)), writes("h")]
    with pytest.raises(KeyError):
        run(activity(nodes, routes={"a": route}))
    nodes = [Node("a", lambda s: {}, catch=(Catch(("any",), "h"),)), writes("h")]
    assert run(activity(nodes, routes={"a": route}))["error"]["type"] == "routing"


def test_a_route_that_returns_a_list_fails_the_step_at_run_time():
    nodes = [writes("a"), writes("b"), writes("c")]
    with pytest.raises(ValueError, match="one node name") as caught:
        run(activity(nodes, routes={"a": lambda state: ["b", "c"]}))
    assert caught.value.mbse_type == "routing"


# --- the flow event -----------------------------------------------------------------------------------------------


def test_the_flow_event_names_each_control_node_a_token_passes():
    seen = record("flow")
    nodes = [
        Control("f", "fork", id="n_f"),
        writes("a"),
        writes("b"),
        Control("j", "join", id="n_j"),
        Control("m", "merge", id="n_m"),
        Control("x", "flow_final", id="n_x"),
        Node("c", lambda s: {}, id="n_c"),
        Control("stop", "activity_final", id="n_stop"),
    ]
    act = activity(nodes, ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "m"), ("m", "c"), ("c", "stop"), entries=("f",))
    run(act)
    assert [(e["node"], e["kind"], e["next"]) for e in seen] == [
        ("n_f", "fork", ["a", "b"]),
        ("n_j", "join", ["n_m"]),
        ("n_m", "merge", ["n_c"]),
        ("n_stop", "activity_final", []),
    ]
    ended = record("flow")
    run(activity([writes("a"), Control("x", "flow_final", id="n_x")], ("a", "x")))
    assert [(e["node"], e["kind"], e["next"]) for e in ended] == [("n_x", "flow_final", [])]


def test_a_join_sends_a_state_event_with_the_keys_that_differ_from_its_first_flow():
    seen = record("state")
    run(fork_join(writes("a", seen={"a": 1}), writes("b", seen={"b": 2})))
    joined = [e["values"] for e in seen if "seen" in e["values"] and "log" in e["values"] and e["values"]["log"] == ["a", "b"]]
    assert joined == [{"log": ["a", "b"], "seen": {"a": 1, "b": 2}}]


# --- descriptions -------------------------------------------------------------------------------------------------


def broken(nodes, *edges, **options):
    return lambda: Activity("Main", keys(), nodes, edges=list(edges), **options)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (broken([writes("a"), writes("b"), writes("c")], ("a", "b"), ("a", "c")), "step 'a' has 2 outgoing edges"),
        (broken([writes("a"), writes("b"), writes("c")], ("a", "c"), ("b", "c")), "step 'c' has 2 incoming flows"),
        (
            broken([writes("a"), control("m", "merge"), writes("b"), writes("c")], ("a", "m"), ("m", "b"), ("m", "c")),
            "merge 'm' has 2 outgoing edges",
        ),
        (
            broken([writes("a"), control("j", "join"), writes("b"), writes("c")], ("a", "j"), ("j", "b"), ("j", "c")),
            "join 'j' has 2 outgoing edges",
        ),
        (broken([control("m", "merge")]), "merge 'm' has 0 outgoing edges"),
        (broken([control("f", "fork")]), "fork 'f' has no outgoing edge"),
        (broken([control("j", "join"), writes("a")], ("j", "a")), "join 'j' has no incoming edge"),
        (broken([control("x", "flow_final"), writes("a")], ("x", "a")), "flow final 'x' has an outgoing edge"),
        (broken([control("x", "activity_final"), writes("a")], ("x", "a")), "activity final 'x' has an outgoing edge"),
        (
            broken([writes("a"), writes("b"), control("f", "fork"), writes("c")], ("a", "f"), ("b", "f"), ("f", "c")),
            "fork 'f' has 2 incoming flows",
        ),
        (broken([writes("a"), writes("b")], (("a", "b"), "b")), "a source is one node name"),
        (broken([writes("a"), writes("b")], ("a", "b"), entries=("zzz",)), "entry names 'zzz'"),
        (broken([writes("a"), control("j", "join")], ("a", "j"), routes={"j": lambda s: "a"}), "not a step"),
        (
            broken([Node("a", lambda s: {}, catch=(Catch(("any",), "h"),)), writes("b"), writes("h")], ("b", "h")),
            "step 'h' has 2 incoming flows",
        ),
    ],
)
def test_a_description_with_an_implicit_fork_merge_join_or_decision_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_several_clauses_of_one_step_going_to_one_handler_count_once_and_a_merge_takes_several():
    catch = (Catch(("llm",), "h"), Catch(("tool",), "h"), Catch(("any",), "h"))
    Activity("Main", keys(), [Node("a", lambda s: {}, catch=catch), writes("h")], entries=("a",))  # builds
    nodes = [writes("a"), writes("b"), control("m", "merge"), writes("c")]
    Activity("Main", keys(), nodes, edges=[("a", "m"), ("b", "m"), ("m", "c")], entries=("a", "b"))  # builds


def test_the_graph_derives_out_and_incoming_in_edge_order():
    nodes = [control("f", "fork"), writes("a"), writes("b"), control("j", "join")]
    act = Activity("Main", keys(), nodes, edges=[("f", "b"), ("f", "a"), ("b", "j"), ("a", "j"), ("j", END)], entries=("f",))
    assert act.out["f"] == ("b", "a") and act.incoming["j"] == ("b", "a")
    assert act.by_name["f"].kind == "fork"


def test_a_step_with_no_state_to_keep_still_leaves_the_input_untouched():
    out = run(activity([fails_quietly()]), {"log": ["in"]})
    assert out["log"] == ["in"]


def fails_quietly() -> Node:
    return Node("a", fails(ValueError("no")), catch=(Catch(("any",), END, key=None),))


def test_an_append_key_of_a_replay_keeps_its_window():
    table = keys(Key("last2", [], reducer="append", window=2))
    act = fork_join(writes("a", last2=[1, 2]), writes("b", last2=[3]), tail="z")
    act = Activity(act.name, table, act.nodes, act.edges, entries=act.entries)
    assert run(act)["last2"] == [2, 3]


def test_fork_join_loop_collapses_completed_lineage_and_keeps_deterministic_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from mbse_runtime import pipeline

    iterations = 120
    lineage_lengths: list[int] = []
    seen_after_join: list[int] = []

    async def branch_a(state: dict[str, Any]) -> dict[str, Any]:
        # Branch A finishes after Branch B, yet replay must still place A before B in every iteration.
        await asyncio.sleep(0)
        return {"log": [f"a{state['x']}"]}

    def branch_b(state: dict[str, Any]) -> dict[str, Any]:
        return {"log": [f"b{state['x']}"]}

    def step_after(state: dict[str, Any]) -> dict[str, Any]:
        nxt = state["x"] + 1
        seen_after_join.append(nxt)
        return {"x": nxt, "log": [f"j{state['x']}"]}

    async def record_lineage(run_obj: Any, step: pipeline.Step, inner: pipeline.Inner) -> None:
        if step.node.name == "after":
            lineage_lengths.append(len(step.token.lineage))
        await inner()

    monkeypatch.setattr(pipeline, "LAYERS", [record_lineage, *pipeline.LAYERS])

    nodes = [
        control("m", "merge"),
        control("f", "fork"),
        Node("a", branch_a),
        Node("b", branch_b),
        control("j", "join"),
        Node("after", step_after),
    ]
    edges = [("m", "f"), ("f", "a"), ("f", "b"), ("a", "j"), ("b", "j"), ("j", "after"), ("after", "m")]
    act = Activity(
        "Main",
        keys(),
        nodes,
        edges=edges,
        routes={"after": lambda s: END if s["x"] >= iterations else "m"},
        entries=("m",),
        max_steps=iterations * 4,
    )
    out = run(act)

    expected = [entry for i in range(iterations) for entry in (f"a{i}", f"b{i}", f"j{i}")]
    assert out["x"] == iterations
    assert out["log"] == expected
    assert len(seen_after_join) == iterations
    assert max(lineage_lengths) == 1  # completed fork-join frames stay collapsed instead of growing O(iterations)


def test_partial_join_nested_loop_and_single_input_join_preserve_order_and_conflicts():
    # Three-branch fork: branches 0 and 1 join partially, run a 2-round inner fork-join loop, then join branch 2,
    # followed by a 1-input join after all forks are complete.
    nodes = [
        control("f_outer", "fork"),
        writes("b0"),
        writes("b1"),
        writes("b2"),
        control("j_partial", "join"),
        control("m_inner", "merge"),
        control("f_inner", "fork"),
        writes("i0"),
        writes("i1"),
        control("j_inner", "join"),
        Node("tick", lambda s: {"x": s["x"] + 1, "log": [f"t{s['x']}"]}),
        control("j_outer", "join"),
        control("j_pass", "join"),
        writes("done"),
    ]
    edges = [
        ("f_outer", "b0"),
        ("f_outer", "b1"),
        ("f_outer", "b2"),
        ("b0", "j_partial"),
        ("b1", "j_partial"),
        ("j_partial", "m_inner"),
        ("m_inner", "f_inner"),
        ("f_inner", "i0"),
        ("f_inner", "i1"),
        ("i0", "j_inner"),
        ("i1", "j_inner"),
        ("j_inner", "tick"),
        ("tick", "m_inner"),
        ("tick", "j_outer"),
        ("b2", "j_outer"),
        ("j_outer", "j_pass"),
        ("j_pass", "done"),
    ]
    act = Activity(
        "Main", keys(), nodes, edges=edges, routes={"tick": lambda s: "j_outer" if s["x"] >= 2 else "m_inner"}, entries=("f_outer",)
    )
    out = run(act)
    assert out["log"] == ["b0", "b1", "i0", "i1", "t0", "i0", "i1", "t1", "b2", "done"]
    assert out["x"] == 2

    # Same topology, but branch 2 also writes the plain "last" key `x` in parallel with `tick`: must raise ParallelWriteError.
    conflict_nodes = [Node("b2", lambda s: {"x": 99}) if n.name == "b2" else n for n in nodes]
    conflict_act = Activity(
        "Main",
        keys(),
        conflict_nodes,
        edges=edges,
        routes={"tick": lambda s: "j_outer" if s["x"] >= 2 else "m_inner"},
        entries=("f_outer",),
    )
    with pytest.raises(ParallelWriteError, match="'tick' and 'b2' both wrote 'x'"):
        run(conflict_act)
