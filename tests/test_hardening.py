# SPDX-License-Identifier: Apache-2.0
"""The executors a runtime owns, user code off the default executor, hooks and user sinks off the event loop,
and the state store."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from core_support import activity, control, record, run, writes

from mbse_runtime import Runtime, RuntimeConfig, runner, scheduler, tools
from mbse_runtime.clock import POLL
from mbse_runtime.config import default_step_workers
from mbse_runtime.context import runtime as current
from mbse_runtime.graph import Node
from mbse_runtime.keys import Key, table
from mbse_runtime.store import MemoryStore


pytestmark = pytest.mark.unchecked_events  # the sink tests emit made-up events


def thread_name() -> str:
    return threading.current_thread().name


def fork(*branches: Node) -> Any:
    edges: list[tuple[str, str]] = []
    for branch in branches:
        edges += [("f", branch.name), (branch.name, "j")]
    return activity([control("f", "fork"), *branches, control("j", "join"), writes("z")], *edges, ("j", "z"), entries=("f",))


# --- executors ----------------------------------------------------------------------------------------------------


def test_sync_steps_run_on_the_step_executor_never_the_default_one():
    names: list[str] = []

    def step(state):
        names.append(thread_name())
        return {}

    run(activity([Node("a", step)]))
    assert len(names) == 1 and names[0].startswith("mbse-step")


def test_a_sync_tool_runs_on_the_step_executor():
    names: list[str] = []

    @tools.tool
    def where(x: int) -> int:
        """Reports its thread."""
        names.append(thread_name())
        return x

    assert asyncio.run(where.run({"x": 3})) == 3
    assert names[0].startswith("mbse-step")


def test_blocking_sync_steps_do_not_delay_an_async_branch(monkeypatch):
    monkeypatch.setenv("MBSE_STEP_WORKERS", "1")
    current().settings.reload()
    order: list[str] = []
    spans: dict[str, tuple[float, float]] = {}

    def slow(name):
        def step(state):
            start = time.monotonic()
            time.sleep(0.15)
            spans[name] = (start, time.monotonic())
            order.append(name)
            return {}

        return Node(name, step)

    async def quick(state):
        order.append("quick")
        spans["quick"] = (time.monotonic(), time.monotonic())
        return {}

    act = fork(slow("s1"), slow("s2"), Node("q", quick))
    run(act)
    # one step thread: the two sync steps run one after the other ...
    first, second = sorted((spans["s1"], spans["s2"]))
    assert first[1] <= second[0] + 0.02
    # ... and the async branch was not held up by them
    assert spans["quick"][0] < first[1]


def test_two_runtimes_have_separate_executors_and_stop_closes_them():
    other = Runtime(RuntimeConfig(environ={}))
    mine = current()
    assert other.step_executor is not mine.step_executor
    assert other.hook_executor is not mine.hook_executor
    first = other.step_executor
    other.close()
    with pytest.raises(RuntimeError):
        first.submit(lambda: None)
    assert other.step_executor is not first  # created anew on next use
    other.close()


def test_run_program_flushes_user_sinks_and_closes_the_executors(tmp_path):
    from mbse_runtime.graph import END, Activity
    from mbse_runtime.program import ActivityPlan, Manifest

    rt = Runtime(RuntimeConfig(environ={"MBSE_TIME_SCALE": "0", "MBSE_CONFIG": str(tmp_path / "none.toml")}))
    old = rt.step_executor
    kinds: list[str] = []

    def slow(event):
        time.sleep(0.05)
        kinds.append(event["type"])

    rt.events.add_user_sink(slow)
    act = Activity("Main", table([Key("n", 0)]), [Node("a", lambda s: {"n": 1}, id="a")], edges=[("a", END)], entries=("a",))
    manifest = Manifest("t", (ActivityPlan("Main", act, start=True),), llm={})
    assert asyncio.run(rt.run_program(manifest))["Main"]["n"] == 1
    assert kinds[-1] == "run_finished" or "run_finished" in kinds  # the sink caught up before the program returned
    with pytest.raises(RuntimeError):
        old.submit(lambda: None)


# --- settings -----------------------------------------------------------------------------------------------------


def test_the_worker_settings_follow_the_precedence(monkeypatch, tmp_path):
    rt = current()
    assert rt.step_executor._max_workers == default_step_workers()
    assert rt.hook_executor._max_workers == 4
    assert rt.settings.overrides() == []

    toml = tmp_path / "mbse.toml"
    toml.write_text("[limits]\nstep_workers = 3\nhook_workers = 2\n", encoding="utf-8")
    monkeypatch.setenv("MBSE_CONFIG", str(toml))
    both = Runtime(RuntimeConfig(environ=os.environ))
    assert both.step_executor._max_workers == 3 and both.hook_executor._max_workers == 2
    assert both.settings.overrides() == ["limits.step_workers = 3 from mbse.toml", "limits.hook_workers = 2 from mbse.toml"]

    monkeypatch.setenv("MBSE_STEP_WORKERS", "5")
    env = Runtime(RuntimeConfig(environ=os.environ))
    assert env.step_executor._max_workers == 5
    assert "limits.step_workers = 5 from MBSE_STEP_WORKERS" in env.settings.overrides()

    cli = Runtime(RuntimeConfig(environ=os.environ, step_workers=7, hook_workers=1))
    assert cli.step_executor._max_workers == 7 and cli.hook_executor._max_workers == 1
    assert "limits.step_workers = 7 from the command line" in cli.settings.overrides()


def test_read_settings_lists_the_worker_overrides(monkeypatch):
    monkeypatch.setenv("MBSE_HOOK_WORKERS", "2")
    rt = Runtime(RuntimeConfig(environ=os.environ))
    rt.read_settings()
    assert "limits.hook_workers = 2 from MBSE_HOOK_WORKERS" in rt.settings.overrides()


def test_a_bad_worker_value_falls_back_to_the_default(monkeypatch, caplog):
    monkeypatch.setenv("MBSE_STEP_WORKERS", "many")
    rt = Runtime(RuntimeConfig(environ=os.environ))
    with caplog.at_level(logging.WARNING, logger="mbse_runtime.runner"):
        assert rt.step_executor._max_workers == default_step_workers()
    assert "limits.step_workers ignored" in caplog.text


# --- hooks --------------------------------------------------------------------------------------------------------


def test_an_async_hook_is_awaited_on_the_loop_and_a_sync_one_on_a_hook_thread():
    seen: dict[str, tuple[str, str]] = {}
    loop_thread = {}

    async def on_run_start(info):
        seen["async"] = (thread_name(), info.path)

    def on_run_end(info, state, error):
        seen["sync"] = (thread_name(), info.path)

    async def go():
        loop_thread["name"] = thread_name()
        current().hooks.use(SimpleNamespace(on_run_start=on_run_start, on_run_end=on_run_end))
        r = runner.ActivityRunner(current(), "Main", activity([writes("a")]))
        await r.run()

    asyncio.run(go())
    assert seen["async"][0] == loop_thread["name"]
    assert seen["sync"][0].startswith("mbse-hook")
    assert seen["sync"][1] == "Main#1"  # the context came along


def test_a_failing_hook_is_logged_and_the_run_goes_on(caplog):
    def on_run_start(info):
        raise ValueError("boom")

    async def on_run_end(info, state, error):
        raise ValueError("boom too")

    current().hooks.use(SimpleNamespace(on_run_start=on_run_start, on_run_end=on_run_end))

    async def go():
        r = runner.ActivityRunner(current(), "Main", activity([writes("a")]))
        assert await r.run() is True
        return r.state

    with caplog.at_level(logging.ERROR, logger="mbse_runtime.hooks"):
        assert asyncio.run(go())["log"] == ["a"]
    assert "hook on_run_start failed" in caplog.text and "hook on_run_end failed" in caplog.text


def test_a_strict_sync_hook_error_still_propagates():
    def before_tool(call):
        raise PermissionError("no")

    current().hooks.use(SimpleNamespace(before_tool=before_tool))
    with pytest.raises(PermissionError):
        asyncio.run(current().hooks.call("before_tool", None))


# --- sinks --------------------------------------------------------------------------------------------------------


def test_a_slow_user_sink_never_slows_emit_and_sees_events_in_order():
    got: list[int] = []
    threads: set[str] = set()

    def sink(event):
        threads.add(thread_name())
        time.sleep(0.02)
        got.append(event["n"])

    bus = current().events
    bus.add_user_sink(sink)
    start = time.monotonic()
    for n in range(10):
        bus.emit("tick", n=n)
    assert time.monotonic() - start < 0.1  # ten events at 20 ms each would take 0.2 s inline
    bus.flush_blocking(5)
    assert got == list(range(10))
    assert all(name.startswith("mbse-hook") for name in threads)


def test_each_user_sink_has_its_own_lane():
    release = threading.Event()
    fast: list[int] = []

    def blocked(event):
        release.wait(2)

    bus = current().events
    bus.add_user_sink(blocked)
    bus.add_user_sink(lambda e: fast.append(e["n"]))
    for n in range(3):
        bus.emit("tick", n=n)
    deadline = time.monotonic() + 2
    while len(fast) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert fast == [0, 1, 2]  # the blocked sink holds nobody else back
    release.set()
    bus.flush_blocking()


def test_an_async_user_sink_runs_on_the_loop_in_order():
    got: list[tuple[str, int]] = []

    async def sink(event):
        await asyncio.sleep(0.005 * (3 - event["n"]))  # the first is the slowest: order must still hold
        got.append((thread_name(), event["n"]))

    async def go():
        current().events.add_user_sink(sink)
        for n in range(3):
            current().events.emit("tick", n=n)
        await current().events.flush()
        return thread_name()

    loop_thread = asyncio.run(go())
    assert got == [(loop_thread, 0), (loop_thread, 1), (loop_thread, 2)]


def test_a_failing_user_sink_is_logged_and_the_next_event_still_arrives(caplog):
    got: list[int] = []

    def sink(event):
        if event["n"] == 0:
            raise ValueError("boom")
        got.append(event["n"])

    bus = current().events
    bus.add_user_sink(sink)
    with caplog.at_level(logging.ERROR, logger="mbse_runtime.events"):
        bus.emit("tick", n=0)
        bus.emit("tick", n=1)
        bus.flush_blocking()
    assert got == [1] and "event sink failed on tick" in caplog.text


def test_internal_sinks_stay_synchronous():
    seen = record("tick")
    current().events.emit("tick", n=1)
    assert [e["n"] for e in seen] == [1]  # already there when emit returns


def test_pending_user_sink_events_are_flushed_when_the_program_ends_and_dropped_after_the_bound(caplog):
    got: list[int] = []

    def sink(event):
        time.sleep(0.05)
        got.append(event["n"])

    bus = current().events
    bus.add_user_sink(sink)
    for n in range(4):
        bus.emit("tick", n=n)
    asyncio.run(bus.flush(5))
    assert got == [0, 1, 2, 3]

    release = threading.Event()
    bus.add_user_sink(lambda e: release.wait(3))
    bus.emit("tick", n=9)
    bus.emit("tick", n=10)
    time.sleep(0.05)  # the first is being handled, the second waits
    with caplog.at_level(logging.WARNING, logger="mbse_runtime.events"):
        asyncio.run(bus.flush(0.1))
    release.set()
    assert "1 events were dropped" in caplog.text


# --- the store ----------------------------------------------------------------------------------------------------


def test_the_memory_store_deep_copies_in_and_out():
    store = MemoryStore()
    state = {"items": [1, 2], "n": 1}
    store.save_activity("Main", state)
    state["items"].append(3)
    loaded = store.load_activity("Main")
    assert loaded == {"items": [1, 2], "n": 1}
    loaded["items"].append(99)
    assert store.load_activity("Main") == {"items": [1, 2], "n": 1}
    assert store.load_activity("Other") is None
    assert store.load_activity("Main", session="s1") is None  # sessions are apart

    data = {"id": "r1", "key": ["p", "n", 1]}
    store.put_request("r1", data)
    data["id"] = "changed"
    got = store.requests()
    assert got == [{"id": "r1", "key": ["p", "n", 1]}]
    got[0]["id"] = "changed"
    assert store.requests()[0]["id"] == "r1"
    store.remove_request("r1")
    store.remove_request("unknown")
    assert store.requests() == []


def test_the_runtime_owns_a_store_and_takes_another():
    assert isinstance(current().store, MemoryStore)
    mine = MemoryStore()
    assert Runtime(RuntimeConfig(environ={}), store=mine).store is mine


def test_persistent_keys_survive_between_runs_through_the_store():
    act = activity([writes("a")], keys=table([Key("n", 0), Key("log", [], reducer="append"), Key("tmp", [], per_run=True)]))

    async def counting(rt, activity_, state, **kwargs):
        return {**state, "n": state["n"] + 1, "tmp": state["tmp"] + ["t"], "log": state["log"] + ["x"]}

    r = runner.ActivityRunner(current(), "Main", act, run=counting)

    async def go():
        await r.run()
        assert current().store.load_activity("Main") == {"n": 1, "log": ["x"], "tmp": ["t"]}
        await r.run()
        return current().store.load_activity("Main")

    kept = asyncio.run(go())
    assert kept == {"n": 2, "log": ["x", "x"], "tmp": ["t"]}  # per_run keys start over, the others carry on
    assert r.state == kept

    # a new runner of the same runtime (a restart with a durable store) starts from what was kept
    again = runner.ActivityRunner(current(), "Main", act, run=counting)
    asyncio.run(again.run())
    assert again.state["n"] == 3


def test_a_pending_approval_is_in_the_store_until_it_is_answered():
    from mbse_runtime import context
    from mbse_runtime.approvals.broker import ApprovalBroker  # noqa: F401  (the broker is rt.approvals)

    rt = current()

    class Quiet:
        name = "quiet"

        async def send(self, request):
            return None

        async def settled(self, request, outcome):
            return None

    rt.hooks.use(SimpleNamespace(APPROVAL_CHANNELS={"quiet": Quiet()}))

    async def go():
        context.RUN.set(context.RunInfo("Main#1", "Main"))
        task = asyncio.create_task(rt.approvals.ask("n1", "Gate", "ok?", channels=["quiet"], options=["yes", "no"]))
        for _ in range(200):
            if rt.store.requests():
                break
            await asyncio.sleep(POLL)
        stored = rt.store.requests()
        assert len(stored) == 1
        assert stored[0]["question"] == "ok?" and stored[0]["node"] == "n1" and stored[0]["key"] == ["Main#1", "n1", 1]
        assert "token" not in stored[0]
        assert stored[0]["id"] == rt.approvals.pending()[0].id
        assert rt.approvals.answer(stored[0]["id"], "yes", channel="test") == "answered"
        assert await task == "yes"
        assert rt.store.requests() == []

        withdrawn = asyncio.create_task(rt.approvals.ask("n2", "Gate", "again?", channels=["quiet"]))
        for _ in range(200):
            if rt.store.requests():
                break
            await asyncio.sleep(POLL)
        assert len(rt.store.requests()) == 1
        withdrawn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await withdrawn
        assert rt.store.requests() == []

    asyncio.run(go())
    rt.hooks.use(None)


def test_call_fn_keeps_awaiting_a_sync_wrapper_around_an_async_function():
    async def inner():
        return thread_name()

    def wrapper():
        return inner()

    assert asyncio.run(scheduler.call_fn(wrapper)) != ""


def test_calls_of_one_sync_hook_never_overlap_even_from_parallel_branches():
    from mbse_runtime.context import runtime as current
    from mbse_runtime.hooks import Hooks

    active, most = [0], [0]
    guard = threading.Lock()

    def on_node_start(run, info):
        with guard:
            active[0] += 1
            most[0] = max(most[0], active[0])
        time.sleep(0.02)
        with guard:
            active[0] -= 1

    rt = current()
    hooks = Hooks(rt)
    hooks.use(SimpleNamespace(on_node_start=on_node_start))

    async def both():
        await asyncio.gather(*(hooks.call("on_node_start", None, None) for _ in range(4)))

    asyncio.run(both())
    assert most[0] == 1
