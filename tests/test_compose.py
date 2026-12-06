# SPDX-License-Identifier: Apache-2.0
"""Composition: calls, parallel maps, teams, and the budgets and paths of nested runs."""

from __future__ import annotations

import asyncio

import pytest
from core_support import activity, fails, keys, record, run, writes

from mbse_runtime import compose, context
from mbse_runtime.clock import POLL
from mbse_runtime.compose import Team
from mbse_runtime.context import runtime as current
from mbse_runtime.errors import ParallelWriteError, RecursionLimitError, StepLimitError
from mbse_runtime.graph import Activity, Catch, Node
from mbse_runtime.keys import Key, table

CALLER = keys(Key("mine", "caller's", shared=False), Key("got", "", shared=False), Key("depth", 0, shared=False))
CALLEE = keys(
    Key("mine", "callee's", shared=False),
    Key("param", "", shared=False),
    Key("out", "", shared=False),
    Key("depth", 0, shared=False),
)


def callee(*nodes, edges=(), **options):
    return Activity("Callee", CALLEE, list(nodes), edges=list(edges), entries=(nodes[0].name,), **options)


def calling(called, name="a", catch=(), **options):
    async def step(state):
        update, final = await compose.call(called, state, **options)
        update["got"] = final.get("out")
        return update

    return Node(name, step, title="Call", catch=catch)


# --- calls --------------------------------------------------------------------------------------------------------


def test_shared_keys_and_arguments_go_in_and_the_callers_locals_stay_out():
    seen = {}
    inner = callee(Node("i", seen.update))
    outer = activity([calling(inner, args={"param": "given"})], keys=CALLER)
    run(outer, {"x": 4, "log": ["before"], "mine": "caller's value"})
    assert (seen["x"], seen["log"], seen["param"]) == (4, ["before"], "given")
    assert seen["mine"] == "callee's"


def test_shared_changes_and_results_come_back_and_appends_only_their_new_items():
    inner = callee(writes("i", x=5, out="done", mine="changed inside"))
    updates = []

    class Hooks:
        @staticmethod
        def on_node_end(run, node, update, error):
            if node.name == "a":
                updates.append(update)

    current().hooks.use(Hooks)
    out = run(activity([calling(inner)], keys=CALLER), {"log": ["before"], "y": 7})
    assert updates == [{"x": 5, "log": ["i"], "got": "done"}]
    assert (out["x"], out["y"], out["log"], out["got"], out["mine"]) == (5, 7, ["before", "i"], "done", "caller's")


def test_every_call_starts_with_fresh_locals():
    table = {**CALLEE, "items": Key("items", [], shared=False)}

    def grow(state):
        state["items"].append(1)
        return {"out": len(state["items"])}

    inner = Activity("Callee", table, [Node("i", grow)], entries=("i",))
    outer = activity([calling(inner), calling(inner, name="b")], ("a", "b"), keys=CALLER)
    assert run(outer)["got"] == 1


def test_a_call_between_modules_takes_a_function_returning_the_activity():
    inner = callee(writes("i", out="lazy"))
    assert run(activity([calling(lambda: inner)], keys=CALLER))["got"] == "lazy"


def test_depth_is_passed_and_the_limit_is_checked():
    depths = []

    async def recurse(state):
        depths.append(state["depth"])
        update, _ = await compose.call(recursive, state, max_depth=3, recursive=True)
        return update

    recursive = Activity("Deep", CALLEE, [Node("i", recurse, title="Recurse")], entries=("i",))
    first = calling(recursive, catch=(Catch(("recursion-limit",), "h"),), max_depth=3)
    out = run(activity([first, writes("h")], keys=CALLER))
    assert depths == [0, 1, 2, 3]
    assert out["error"] == {
        "type": "recursion-limit",
        "message": "recursion limit of «activity» Deep (3) reached at depth 4",
        "step": "Recurse",
        "attempts": 1,
    }


def test_a_recursion_limit_nobody_catches_fails_the_run():
    async def recurse(state):
        await compose.call(recursive, state, max_depth=1, recursive=True)

    recursive = Activity("Deep", CALLEE, [Node("i", recurse)], entries=("i",))
    with pytest.raises(RecursionLimitError):
        run(recursive)


def test_a_failure_leaves_the_callee_with_its_step_and_type_for_the_callers_clauses():
    inner = callee(writes("first", x=9), Node("i", fails(TimeoutError("late")), title="Inner"), edges=[("first", "i")])
    out = run(activity([calling(inner, catch=(Catch(("timeout",), "h"),)), writes("h")], keys=CALLER))
    assert out["error"] == {"type": "timeout", "message": "late", "step": "Inner", "attempts": 1}
    assert (out["x"], out["log"]) == (0, ["h"])  # nothing of the failed call comes back


def test_an_unguarded_inner_failure_is_reported_by_the_calling_step():
    inner = callee(Node("i", fails(ValueError("bad")), title="Inner", kind="llm", guard=False))
    out = run(activity([calling(inner, catch=(Catch(("any",), "h"),)), writes("h")], keys=CALLER))
    assert (out["error"]["step"], out["error"]["type"]) == ("Call", "python")


def test_a_parallel_write_leaves_the_callee_like_any_failure():
    inner = Activity("Callee", CALLEE, [writes("i", x=1), writes("j", x=2)], entries=("i", "j"))
    with pytest.raises(ParallelWriteError) as caught:
        run(activity([calling(inner)], keys=CALLER))
    assert caught.value.mbse_step == "Call"


def test_nested_runs_share_the_resources_and_get_their_paths():
    seen = []

    async def look(state):
        seen.append(context.current_run())

    inner = callee(Node("i", look))

    async def middle(state):
        seen.append(context.current_run())
        await compose.call(inner, state)

    outer = activity(
        [calling(Activity("Middle", CALLEE, [Node("m", middle)], entries=("m",)), name="step")], entries=("step",), keys=CALLER
    )
    run(outer, path="Main#3")
    assert [(r.path, r.activity, r.depth) for r in seen] == [("Main#3/step", "Middle", 1), ("Main#3/step/m", "Callee", 2)]
    assert seen[0].resources is seen[1].resources and seen[0].resources.closed


def test_nested_runs_emit_their_events_under_their_own_path():
    seen = record()
    run(activity([calling(callee(writes("i")))], keys=CALLER), path="Main#2")
    assert [(event["type"], event["run_path"], event.get("node")) for event in seen if event["run_path"] == "Main#2/a"] == [
        ("run_started", "Main#2/a", None),
        ("node_started", "Main#2/a", "i"),
        ("node_finished", "Main#2/a", "i"),
        ("state", "Main#2/a", None),
        ("run_finished", "Main#2/a", None),
    ]
    nested = [event for event in seen if event["run_path"] == "Main#2/a"]
    assert {event["activity"] for event in nested} == {"Callee"}
    assert nested[0]["calls"] == ["a"] and nested[-1]["error"] is None  # the call step on the way (its name: it has no id)
    assert {event.get("node") for event in seen if event["type"].startswith("node") and event["run_path"] == "Main#2"} == {"a"}


def test_a_failed_nested_run_finishes_with_its_error():
    seen = record("run_finished")
    with pytest.raises(RuntimeError):
        run(activity([calling(callee(Node("i", fails(RuntimeError("deep")))))], keys=CALLER))
    assert [(event["run_path"], event["error"]) for event in seen] == [("Main#1/a", "deep")]


def test_team_workers_report_their_steps_with_the_team_and_the_item_path():
    seen = record("node_started", "node_finished")

    async def worker(state):
        return {"team_results": [{"node": "w", "worker": "W", "output": state["item"]}]}

    async def aggregate(state):
        return {"team_updates": [{}]}

    team = compose.Team("crew", "map", [Node("w", worker, id="node_w")], aggregate, over="items", item_key="item")

    async def lead(state):
        await compose.run_team(team, state)
        return {}

    keys = table([Key("items", ["p", "q"]), Key("item", None)])
    run(Activity("Main", keys, [Node("lead", lead, id="node_lead")], entries=("lead",)))
    workers = [(event["type"], event["run_path"]) for event in seen if event.get("team") == "crew"]
    assert sorted(workers) == sorted(
        [
            ("node_started", "Main#1/crew[0]/w"),
            ("node_finished", "Main#1/crew[0]/w"),
            ("node_started", "Main#1/crew[1]/w"),
            ("node_finished", "Main#1/crew[1]/w"),
        ]
    )
    assert all(event["node"] == "node_w" for event in seen if event.get("team") == "crew")


@pytest.mark.parametrize("process", ["map", "sequential"])
def test_a_team_workers_run_names_the_team_step_on_its_way(process):
    """A worker runs on the way through its team step: what it starts (a call, a question) names the lead in `calls`,
    for every kind of team (a sequential or hierarchical worker runs in the lead's run, a map's in its item's)."""
    seen: list[tuple[str, ...]] = []

    async def worker(state):
        seen.append(context.RUN.get().calls)
        return {"team_results": [{"node": "w", "worker": "W", "output": ""}]}

    async def aggregate(state):
        return {"team_updates": [{}]}

    options = {"over": "items", "item_key": "item"} if process == "map" else {}
    team = compose.Team("crew", process, [Node("w", worker, id="node_w")], aggregate, **options)

    async def lead(state):
        await compose.run_team(team, state)
        return {}

    keys = table([Key("items", ["p"]), Key("item", None)])
    run(Activity("Main", keys, [Node("lead", lead, id="node_lead")], entries=("lead",)))
    assert seen == [("node_lead",)]


def test_a_call_outside_a_run_is_a_run_of_its_own():
    closed = []

    async def step(state):
        async def close():
            closed.append(context.run_path())

        context.resources().on_close(close)
        return {"x": 3}

    update, final = asyncio.run(compose.call(callee(Node("i", step)), {"x": 0}))
    assert update == {"x": 3} and final["x"] == 3 and len(closed) == 1


# --- step limits of nested runs -----------------------------------------------------------------------------------


def stepping(length, **options):
    nodes = [Node(f"s{number:02}", lambda state: None) for number in range(1, length + 1)]
    edges = [(f"s{i:02}", f"s{i + 1:02}") for i in range(1, length)]
    return callee(*nodes, edges=edges, **{"max_steps": 1000, **options})


def test_a_callee_runs_under_its_own_step_limit_not_the_callers():
    run(activity([calling(stepping(20))], keys=CALLER, max_steps=3))  # the call is one step of the caller
    with pytest.raises(StepLimitError, match=r"«activity» Callee reached its step limit \(5 steps"):
        run(activity([calling(stepping(6, max_steps=5))], keys=CALLER, max_steps=50))


def test_a_call_counts_one_step_for_its_caller():
    nodes = [calling(stepping(9)), writes("b"), writes("c")]
    assert run(activity(nodes, ("a", "b"), ("b", "c"), keys=CALLER, max_steps=3))["log"] == ["b", "c"]
    with pytest.raises(StepLimitError, match="«activity» Main"):
        run(activity(nodes, ("a", "b"), ("b", "c"), keys=CALLER, max_steps=2))


# --- maps and teams -----------------------------------------------------------------------------------------------

TEAM_KEYS = keys(Key("items", []), Key("item", ""), Key("got", []), Key("summary", ""))


def team_step(team):
    async def step(state):
        final = await compose.run_team(team, state)
        return compose.merge_updates(final.get("team_updates", []))

    return Node("crew", step, title="Crew", kind="llm", catch=(Catch(("any",), "h"),))


def run_crew(team, state=None, **options):
    act = activity([team_step(team), writes("h")], entries=("crew",), keys=TEAM_KEYS, **options)
    return run(act, state or {}, path="Main#1")


def aggregate(state):
    lines = compose.team_lines(state.get("team_results", []))
    update = {"summary": lines}
    return {**update, "team_updates": [update]}


def mapped(*workers, **options):
    return Team("crew", "map", workers=workers, aggregate=options.pop("aggregate", aggregate), over="items", item_key="item", **options)


def test_a_map_runs_every_item_and_worker_at_once_and_orders_by_item_then_worker():
    running = []
    most = []

    def worker(name):
        async def body(state):
            running.append(name)
            most.append(len(running))
            await asyncio.sleep(0.01 * (3 - state["item"]))  # the last item ends first
            running.pop()
            return {"team_results": [{"node": name, "worker": name.upper(), "output": state["item"], "item": state["team_item"]}]}

        return Node(name, body)

    out = run_crew(mapped(worker("w"), worker("v")), {"items": [0, 1, 2]})
    assert max(most) == 6
    assert out["summary"] == "- W: 0\n- V: 0\n- W: 1\n- V: 1\n- W: 2\n- V: 2"


def test_a_map_may_be_capped(monkeypatch):
    monkeypatch.setenv("MBSE_MAP_CONCURRENCY", "2")
    running = []
    most = []

    async def body(state):
        running.append(1)
        most.append(len(running))
        await asyncio.sleep(POLL)
        running.pop()
        return {}

    run_crew(mapped(Node("w", body)), {"items": [1, 2, 3, 4, 5]})
    assert max(most) == 2


@pytest.mark.parametrize(("value", "items"), [([1, 2], [1, 2]), ([], []), ("", []), (None, []), ("one", ["one"]), (0, [0])])
def test_what_a_map_takes_as_items(value, items):
    assert compose.items_of(value) == items


def test_an_empty_map_goes_straight_to_the_aggregation():
    out = run_crew(mapped(Node("w", fails(AssertionError("no items")))), {"items": []})
    assert out["summary"] == "(none)"


def test_a_map_hands_back_only_its_team_updates():
    def worker(state):
        return {"x": 99, "team_results": []}

    assert run_crew(mapped(Node("w", worker)), {"items": [1]})["x"] == 0


def test_pins_are_collected_per_item():
    table = {**TEAM_KEYS}

    async def worker(state):
        item = state["team_item"]
        pins = {"got": state["item"], "log": [state["item"]], "seen": {state["item"]: item}}
        return {"team_pins": [{"item": item, "node": "w", "update": pins}]}

    def lead(state):
        collected = compose.collect_pins([pin["update"] for pin in state["team_pins"]])
        return {"team_updates": [collected, {"summary": "ok"}]}

    team = mapped(Node("w", worker), aggregate=lead, pins=True)
    out = run(activity([team_step(team), writes("h")], entries=("crew",), keys=table), {"items": ["p", "q"]})
    assert (out["got"], out["log"], out["seen"], out["summary"]) == (["p", "q"], ["p", "q"], {"p": 0, "q": 1}, "ok")


def test_map_items_have_their_own_paths_and_a_call_worker_is_that_run():
    seen = []

    async def look(state):
        seen.append((context.run_path(), state["param"]))

    inner = callee(Node("i", look))

    async def worker(state):
        await compose.call(inner, state, args={"param": state["item"]})
        seen.append((context.run_path(), "item"))
        return {}

    run_crew(mapped(Node("sub", worker)), {"items": ["p", "q"]})
    assert sorted(seen) == sorted(
        [
            ("Main#1/crew[0]/sub", "p"),
            ("Main#1/crew[0]/sub", "item"),
            ("Main#1/crew[1]/sub", "q"),
            ("Main#1/crew[1]/sub", "item"),
        ]
    )


def test_a_failing_worker_fails_the_team_step_and_cancels_the_other_items():
    cancelled = []

    async def worker(state):
        if state["item"] == "bad":
            raise RuntimeError("worker broke")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(state["item"])
            raise

    out = run_crew(mapped(Node("w", worker)), {"items": ["good", "bad"]})
    assert cancelled == ["good"]
    assert out["error"] == {"type": "llm", "message": "worker broke", "step": "Crew", "attempts": 1}


def test_a_team_workers_callee_counts_its_own_steps_against_its_own_limit():
    async def worker(state):
        await compose.call(stepping(10, max_steps=10), state)
        return {}

    assert run_crew(mapped(Node("w", worker)), {"items": [1]}, max_steps=5)["error"] == {}  # the team has 2 turns, 10 <= 10

    async def long_worker(state):
        await compose.call(stepping(11, max_steps=10), state)
        return {}

    out = run_crew(mapped(Node("w", long_worker)), {"items": [1]})
    assert out["error"]["message"].startswith("«activity» Callee reached its step limit (10 steps")


def test_a_map_counts_each_item_and_worker_and_the_aggregation_against_the_teams_limit():
    workers = (Node("w", lambda state: {}), Node("v", lambda state: {}))
    assert run_crew(mapped(*workers, max_steps=7), {"items": [1, 2, 3]})["error"] == {}  # 3 x 2 + 1
    out = run_crew(mapped(*workers, max_steps=6), {"items": [1, 2, 3]})
    assert out["error"]["message"] == ("team crew reached its step limit (6 steps). Raise the team's max steps, or check its rounds.")


def in_turn(name):
    async def body(state):
        update = {"x": name, "log": [name]}
        result = {"node": name, "worker": name, "output": ",".join(state["log"])}
        return {**update, "team_updates": [update], "team_results": [result]}

    return Node(name, body)


def test_a_sequential_team_takes_each_worker_once_in_order_and_each_sees_the_last():
    team = Team("crew", "sequential", workers=[in_turn("w2"), in_turn("w1")], aggregate=aggregate)
    out = run_crew(team)
    assert team.max_steps == 9
    assert (out["x"], out["log"]) == ("w1", ["w2", "w1"])
    assert out["summary"] == "- w2: \n- w1: w2"


def test_a_hierarchical_lead_picks_until_finish():
    picks = iter(["b", "b", "a", "FINISH"])
    team = Team(
        "crew",
        "hierarchical",
        workers=[in_turn("a"), in_turn("b")],
        aggregate=aggregate,
        supervisor=lambda state: {"team_next": next(picks)},
        max_steps=11,
    )
    assert run_crew(team)["log"] == ["b", "b", "a"]


def test_a_team_stops_at_its_own_step_limit():
    team = Team(
        "crew", "hierarchical", workers=[in_turn("a")], aggregate=aggregate, supervisor=lambda state: {"team_next": "a"}, max_steps=7
    )
    assert run_crew(team)["error"]["message"] == (
        "team crew reached its step limit (7 steps). Raise the team's max steps, or check its rounds."
    )


def test_a_supervisor_cannot_choose_a_stranger():
    team = Team(
        "crew", "hierarchical", workers=[in_turn("a")], aggregate=aggregate, supervisor=lambda state: {"team_next": "zzz"}, max_steps=7
    )
    assert "'zzz'" in run_crew(team)["error"]["message"]


def test_a_team_workers_tool_loop_sees_no_state_and_remembers_nothing_unless_the_lead_has_a_tool_run():
    seen = []

    async def worker(state):
        node = context.current_node()
        seen.append((node.id, context.run_state().get("x")))
        node.extra["log"] = ["remembered"]
        return {}

    plain = run_crew(mapped(Node("w", worker, id="worker_id")), {"items": [1], "x": 5})
    shared = run_crew(mapped(Node("w", worker, id="worker_id"), tool_run=True), {"items": [1], "x": 5})
    assert seen == [("worker_id", None), ("crew", 5)]
    assert (plain["log"], shared["log"]) == ([], ["remembered"])


@pytest.mark.parametrize(
    "options",
    [
        {"process": "round-robin"},
        {"process": "map"},
        {"process": "hierarchical", "supervisor": lambda state: {}},
        {"process": "hierarchical", "max_steps": 7},
    ],
)
def test_a_broken_team_is_refused(options):
    with pytest.raises(ValueError):
        Team("crew", workers=[], aggregate=aggregate, **options)


# --- the generated code's helpers ---------------------------------------------------------------------------------


def test_subgraph_update_reduces_appends_to_their_new_items():
    before = {"a": [1, 2], "b": [1], "c": 1, "d": [1]}
    after = {"a": [1, 2, 3], "b": [9], "c": 1, "d": [1]}
    assert compose.subgraph_update(before, after, {"a", "b", "d"}) == {"a": [3], "b": [9]}


def test_merge_updates_and_collect_pins():
    updates = [{"a": [1], "m": {"x": 1}, "v": 1}, {"a": [2], "m": {"y": 2}, "v": 2}]
    assert compose.merge_updates(updates, {"a"}, {"m"}) == {"a": [1, 2], "m": {"x": 1, "y": 2}, "v": 2}
    assert compose.collect_pins(updates, {"a"}, {"m"}) == {"a": [1, 2], "m": {"x": 1, "y": 2}, "v": [1, 2]}


def test_choosing_a_worker():
    names = {"n1": "Writer", "n2": "Critic"}
    assert compose.pick_worker("Critic first, then the writer", names) == "n2"
    assert compose.pick_worker("finish, not the writer", names) == "FINISH"
    assert compose.pick_worker("nobody", names) == "FINISH"
    done = {"team_results": [{"node": "n1"}]}
    assert compose.next_in_order({}, names) == "n1"
    assert compose.next_in_order(done, names) == "n2"
    assert compose.next_in_order(done, names, max_rounds=1) == "FINISH"


def test_member_hook_and_event_order_matches_pipeline_on_success_and_failure() -> None:
    import types
    from collections.abc import Callable
    from typing import Any

    from mbse_runtime import END, Runtime, failures, scheduler

    def run_order(worker_fn: Callable[[dict[str, Any]], Any], expect_error: type[Exception] | None = None) -> list[str]:
        trace: list[str] = []
        rt = Runtime()
        rt.events.add_sink(
            lambda ev: trace.append(ev["type"]) if ev.get("type") in ("node_started", "node_finished") and ev.get("node") == "w" else None
        )

        hooks = types.ModuleType("test_hooks")
        hooks.__dict__["on_node_start"] = lambda _run, info: trace.append("on_node_start") if info.name == "w" else None
        hooks.__dict__["on_node_end"] = lambda _run, info, _upd, err: (
            trace.append(f"on_node_end:{err is not None}") if info.name == "w" else None
        )
        rt.hooks.use(hooks)

        def wrapped(state: dict[str, Any]) -> Any:
            trace.append("work")
            return worker_fn(state)

        team = Team("crew", "sequential", workers=[Node("w", wrapped, id="w")], aggregate=aggregate)

        async def team_step(state: dict[str, Any]) -> dict[str, Any]:
            await compose.run_team(team, state)
            return {}

        act = Activity(
            "Main",
            keys=table([Key("log", [], reducer="append"), Key("out", "")]),
            nodes=[Node("crew", team_step, id="crew")],
            edges=[("crew", END)],
            entries=("crew",),
        )
        try:
            with rt.activate():
                if expect_error is not None:
                    with pytest.raises(expect_error):
                        asyncio.run(scheduler.run_activity(rt, act, {}))
                else:
                    asyncio.run(scheduler.run_activity(rt, act, {}))
        finally:
            rt.close()
        return trace

    assert run_order(lambda _s: {"team_results": [{"node": "w", "worker": "w", "output": "ok"}]}) == [
        "node_started",
        "on_node_start",
        "work",
        "node_finished",
        "on_node_end:False",
    ]
    assert run_order(lambda _s: (_ for _ in ()).throw(ValueError("boom")), expect_error=ValueError) == [
        "node_started",
        "on_node_start",
        "work",
        "node_finished",
        "on_node_end:True",
    ]
    assert run_order(lambda _s: "not-a-mapping", expect_error=ValueError) == [
        "node_started",
        "on_node_start",
        "work",
        "node_finished",
        "on_node_end:True",
    ]

    # Shared call_fn handles sync, async, callable objects with async __call__, sync wrapper returning awaitable, and kwargs
    class AsyncCallable:
        async def __call__(self, x: int, *, factor: int = 1) -> int:
            return x * factor

    async def exercise_call_fn() -> tuple[int, int, int]:
        a = await context.call_fn(lambda v, *, add=0: v + add, 2, add=3)
        b = await context.call_fn(AsyncCallable(), 4, factor=5)

        async def inner(v: int) -> int:
            return v * 10

        def sync_wrapper(v: int) -> Any:
            return inner(v)

        c = await context.call_fn(sync_wrapper, 7)
        return a, b, c

    assert asyncio.run(exercise_call_fn()) == (5, 20, 70)

    # Shared make_error preserves builtin reuse, multi-arg fallback, and custom bases
    assert type(failures.make_error("builtins.ValueError", "bad")) is ValueError
    assert type(failures.make_error("UnicodeDecodeError", "bad")).__name__ == "UnicodeDecodeError"

    class CustomBase(Exception):
        pass

    custom = failures.make_error("ValueError", "bad", bases=(CustomBase,), use_builtins=False)
    assert isinstance(custom, CustomBase)
    assert type(custom).__name__ == "ValueError"
